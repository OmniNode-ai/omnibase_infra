# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab build attest: push under the configured repository prefix and one attestation per merge tag (OMN-27641)."""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_lab_build_attest_request import (
    ModelLabBuildAttestRequest,
)
from omnibase_infra.models.model_lab_build_attest_result import (
    ModelLabBuildAttestResult,
)

logger = logging.getLogger(__name__)

#: curl --fail exit code for an HTTP 4xx answer: the tag is absent.
_CURL_HTTP_ERROR = 22

RunCommand = Callable[..., "subprocess.CompletedProcess[str]"]


def _truncate(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit] + "..."


def _parse_digest_header(output: str) -> str | None:
    """Extract the Docker-Content-Digest value from curl headers, or None."""
    for line in output.splitlines():
        if line.lower().startswith("docker-content-digest:"):
            return line.split(":", 1)[1].strip()
    return None


def _parse_local_digests(stdout: str, remote_digest: str) -> bool:
    """Return True if any repo digest in the JSON list ends with *remote_digest*."""
    try:
        digests: list[str] = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return False
    return any(d.endswith(remote_digest) for d in digests)


#: OMN-27641. A Docker daemon on the containerd image store pushes an OCI manifest, and a
#: registry answers a manifest read only in a media type the request accepts: asking for
#: the Docker v2 type alone reads a pushed OCI tag as absent. Every type a push can leave.
_MANIFEST_ACCEPT: tuple[str, ...] = (
    "-H",
    "Accept: application/vnd.oci.image.manifest.v1+json",
    "-H",
    "Accept: application/vnd.oci.image.index.v1+json",
    "-H",
    "Accept: application/vnd.docker.distribution.manifest.v2+json",
    "-H",
    "Accept: application/vnd.docker.distribution.manifest.list.v2+json",
)


class HandlerLabBuildAttest:
    """Push images and write one attestation per merge tag. ``handle`` never raises."""

    def __init__(
        self,
        *,
        run: RunCommand,
        read_secret: Callable[[str], str] | None = None,
    ) -> None:
        self._run = run
        self._read_secret = read_secret
        self._read_config = ""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    def handle(self, request: ModelLabBuildAttestRequest) -> ModelLabBuildAttestResult:
        try:
            return self._handle(request)
        except Exception as exc:
            logger.exception("lab build attest raised unexpectedly")
            return ModelLabBuildAttestResult(
                ok=False,
                evidence=_truncate(str(exc)),
            )

    # ------------------------------------------------------------------
    def _handle(self, request: ModelLabBuildAttestRequest) -> ModelLabBuildAttestResult:
        provenance = request.provenance

        # --- step a: revision vector & dirty-sibling check ---------------
        revision_vector: dict[str, str] = {
            "omnibase_infra": str(provenance["infra_vcs_ref"]),
        }
        per_repo = provenance.get("per_repo_vcs_provenance") or {}
        siblings = per_repo.get("siblings", {}) if isinstance(per_repo, dict) else {}
        for name, info in siblings.items():
            if info.get("vcs_dirty", False):
                return ModelLabBuildAttestResult(
                    ok=False,
                    evidence=f"sibling {name} has vcs_dirty=true",
                )
            vcs_ref = info.get("vcs_ref", "")
            if not vcs_ref:
                return ModelLabBuildAttestResult(
                    ok=False,
                    evidence=f"sibling {name} has empty vcs_ref",
                )
            revision_vector[name] = vcs_ref

        login_refusal = self._authenticate(request)
        if login_refusal is not None:
            return login_refusal

        request.attestation_dir.mkdir(parents=True, exist_ok=True)
        attestation_path = request.attestation_dir / f"{request.tag}.json"

        # --- steps b–d: per-image remote digest check --------------------
        # Phase 1: check all images for refusal before pushing any.
        image_plans: list[tuple[str, str, str, str | None]] = []
        # Each entry: (name, local_ref, remote_ref, remote_digest_or_None)

        for name, local_ref in request.images.items():
            remote = f"{request.push_registry}/{request.repository_prefix}/{name}:{request.tag}"
            url = (
                f"http://{request.push_registry}/v2/"
                f"{request.repository_prefix}/{name}/manifests/{request.tag}"
            )
            remote_digest = self._read_remote_digest(
                url, request.command_timeout_seconds
            )

            if remote_digest is not None:
                # Tag exists — check local digests for match (noop) or refusal.
                local_digests_out = self._run(
                    [
                        "docker",
                        "image",
                        "inspect",
                        "--format",
                        "{{json .RepoDigests}}",
                        local_ref,
                    ],
                    timeout=request.command_timeout_seconds,
                )
                if local_digests_out.returncode != 0:
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence=(
                            f"docker image inspect {local_ref} failed: "
                            f"{_truncate(str(local_digests_out.stderr or ''))}"
                        ),
                    )
                if not _parse_local_digests(
                    str(local_digests_out.stdout or ""), remote_digest
                ):
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence=(
                            f"image {name}: local digests do not match remote "
                            f"{remote_digest}; refusing to overwrite"
                        ),
                    )
                # Noop for this image — no push needed.
                image_plans.append((name, local_ref, remote, remote_digest))
            else:
                # Tag absent — will need push.
                image_plans.append((name, local_ref, remote, None))

        # --- step e (re-check): if file exists with different digests, refuse
        # We need to know the digests first. For images that are noop, we
        # already have the digest. For images that need push, we'll get it after.
        # But we must refuse BEFORE pushing if the file exists with different digests.
        # So check now with whatever digests we can determine.
        if attestation_path.exists():
            try:
                existing_record = json.loads(attestation_path.read_text())
                existing_digests = existing_record.get("digests", {})
                # For noop images we know the digest; for push images we don't yet.
                # If any noop image's digest differs from existing, refuse.
                for name, _local, _remote, digest in image_plans:
                    if digest is not None and name in existing_digests:
                        if existing_digests[name] != digest:
                            return ModelLabBuildAttestResult(
                                ok=False,
                                evidence=(
                                    f"attestation file already exists with "
                                    f"different digests for {name}"
                                ),
                            )
            except (json.JSONDecodeError, OSError):
                pass

        # --- step c: push images that need it ----------------------------
        digests: dict[str, str] = {}
        any_pushed = False

        for name, local_ref, remote, remote_digest in image_plans:
            if remote_digest is not None:
                # Noop — already in registry with matching digest.
                digests[name] = remote_digest
            else:
                # Tag and push.
                tag_result = self._run(
                    ["docker", "tag", local_ref, remote],
                    timeout=request.command_timeout_seconds,
                )
                if tag_result.returncode != 0:
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence=(
                            f"docker tag {local_ref} {remote} failed: "
                            f"{_truncate(str(tag_result.stderr or ''))}"
                        ),
                    )
                push_result = self._run(
                    ["docker", "push", remote],
                    timeout=request.push_timeout_seconds,
                )
                if push_result.returncode != 0:
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence=(
                            f"docker push {remote} failed: "
                            f"{_truncate(str(push_result.stderr or ''))}"
                        ),
                    )
                any_pushed = True

                # Re-read digest after push.
                url = (
                    f"http://{request.push_registry}/v2/"
                    f"{request.repository_prefix}/{name}/manifests/{request.tag}"
                )
                new_digest = self._read_remote_digest(
                    url, request.command_timeout_seconds
                )
                if new_digest is None:
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence=(f"could not read digest for {name} after push"),
                    )
                digests[name] = new_digest

        # --- step e: write attestation file ------------------------------
        record = {
            "tag": request.tag,
            "revision_vector": revision_vector,
            "digests": digests,
            "built_at": provenance.get("build_time", ""),
        }

        if attestation_path.exists():
            try:
                existing_record = json.loads(attestation_path.read_text())
                if existing_record.get("digests") == digests:
                    # Same digests — do not rewrite.
                    return ModelLabBuildAttestResult(
                        ok=True,
                        noop=not any_pushed,
                        evidence="attestation already up to date",
                        attestation_path=attestation_path,
                    )
                else:
                    return ModelLabBuildAttestResult(
                        ok=False,
                        evidence="attestation file exists with different digests",
                    )
            except (json.JSONDecodeError, OSError):
                pass

        attestation_path.write_text(json.dumps(record, indent=2))

        return ModelLabBuildAttestResult(
            ok=True,
            noop=not any_pushed,
            evidence=f"pushed and attested {len(digests)} image(s)",
            attestation_path=attestation_path,
        )

    # ------------------------------------------------------------------
    def tag_in_registry(
        self, registry: str, repository: str, tag: str, timeout: int
    ) -> bool:
        """Whether a registry manifest HEAD finds ``repository:tag`` (OMN-27641)."""
        url = f"http://{registry}/v2/{repository}/manifests/{tag}"
        return self._read_remote_digest(url, timeout) is not None

    def _authenticate(
        self, request: ModelLabBuildAttestRequest
    ) -> ModelLabBuildAttestResult | None:
        """Log in as the push identity, or refuse. None when anonymous or logged in.

        The secret is read from the dev store by its KEY NAME and travels on stdin only:
        ``docker login --password-stdin`` and a ``curl -K -`` config. It is in no argv,
        no evidence string and no attestation.
        """
        self._read_config = ""
        if not request.push_secret_key:
            return None
        if not request.push_username or self._read_secret is None:
            return ModelLabBuildAttestResult(
                ok=False,
                evidence=(
                    f"push secret key {request.push_secret_key} needs a push "
                    "username and a secret reader"
                ),
            )
        secret = self._read_secret(request.push_secret_key)
        login = self._run(
            [
                "docker",
                "login",
                request.push_registry,
                "-u",
                request.push_username,
                "--password-stdin",
            ],
            timeout=request.command_timeout_seconds,
            input=secret,
        )
        if login.returncode != 0:
            return ModelLabBuildAttestResult(
                ok=False,
                evidence=(
                    f"docker login {request.push_registry} as "
                    f"{request.push_username} failed with exit {login.returncode}"
                ),
            )
        self._read_config = f'user = "{request.push_username}:{secret}"\n'
        return None

    def _read_remote_digest(self, url: str, timeout: int) -> str | None:
        """Return the Docker-Content-Digest or None if the tag is absent."""
        if self._read_config:
            result = self._run(
                ["curl", "-sfI", "-K", "-", *_MANIFEST_ACCEPT, url],
                timeout=timeout,
                input=self._read_config,
            )
        else:
            result = self._run(
                ["curl", "-sfI", *_MANIFEST_ACCEPT, url], timeout=timeout
            )
        if result.returncode == _CURL_HTTP_ERROR:
            return None
        if result.returncode != 0:
            raise RuntimeError(
                f"reading {url} exited {result.returncode}: "
                f"{_truncate(str(result.stderr or ''))}"
            )
        return _parse_digest_header(str(result.stdout or ""))

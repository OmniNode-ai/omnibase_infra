# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shadow roll handler: the lab Kubernetes lane follows every successful dev roll (OMN-27565).

Step 3 of the lab-dev-to-Kubernetes plan. Merges deploy to the Compose dev lane
and nothing deployed to the lab Kubernetes namespace after the
cluster apply was deleted on 2026-11-10 (OMN-23521). This module is the
replacement, and it is deliberately NOT the thing that was deleted:

* The Compose roll stays the lane of record. This runs AFTER the job's terminal
  event is published, on a worker of its own, so it can neither fail nor delay
  the Docker roll. A failed shadow roll is a loud log line and a failing
  lab lane record, and nothing else.
* It writes with the ``lab-deploy`` ServiceAccount's kubeconfig
  (``DEPLOY_AGENT_LAB_KUBECONFIG``), never the node's cluster-admin file. With no
  kubeconfig configured it records that fact as a failing check and stops: the
  identity is declared in the overlay source and created only on the operator's yes.
* It touches the Kubernetes broker and database only through the overlay's own
  apply, and never the Compose broker or database.
* Every lab name (the namespace, the apply script, the registry repositories) is a
  setting the agent's environment supplies; none is written here. An unset one is a
  recorded failure that names the variable.

What a roll does, in order, each step a named check in the record:

1. ``shadow_identity`` -- the kubeconfig exists.
2. ``images_pushed`` -- the roll's runtime and infra-migrate images (tagged under
   the dev lane lock by ``capture_compose_inputs``) are pushed to the lab
   registry under the same tag.
3. ``companion_images`` -- the onex-api and cloud-migrate images, which a Compose
   roll does not rebuild per merge, are carried forward at the NEWEST tag the
   registry already holds. Named in the evidence, never guessed: an empty
   repository is a refusal.
4. ``overlay_applied`` -- the apply script with ``--namespaced-only`` against the
   archived overlay source, pinned to those four images, into the configured
   namespace only. The script waits for every Deployment to roll out and for
   both migrate bundles, so exit 0 IS the rollout wait.
5. ``runtime_pin_readback`` -- the live ``omninode-runtime`` Deployment names the
   pinned image. An apply that exits 0 and left the old image is the failure this
   catches.

The handler returns the checks; the deploy agent writes them as the record the
deleted apply used to write (``/lab-overlay/<sha>``), so the existing
lab lane receipt reader needs no change. Every external command goes
through the injected ``run``, so each failure mode is reachable without Docker, a
registry or a cluster, and no step raises: a failure is a failing check.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_lab_shadow_roll_check import ModelLabShadowRollCheck
from omnibase_infra.models.model_lab_shadow_roll_request import (
    ModelLabShadowRollRequest,
)
from omnibase_infra.models.model_lab_shadow_roll_result import ModelLabShadowRollResult

logger = logging.getLogger(__name__)

#: The Deployment whose pinned image the readback compares. The shared lane's
#: main runtime; the sixteen other runtime-family workloads take the same image
#: from the same kustomize override.
RUNTIME_DEPLOYMENT = "omninode-runtime"

#: ``<stamp>-<sha8>``. The agent stamps ``%Y%m%dT%H%M%SZ``; hand-pushed tags use
#: ``%Y%m%dT%H%MZ``. Both parse, and sort by time.
_TAG_RE = re.compile(r"^(\d{8}T\d{4})(\d{2})?Z-[0-9a-f]{8}$")

#: The settings the agent's environment must supply, by variable name, for the
#: evidence of a roll that is not configured.
SETTING_VARIABLES = {
    "kubeconfig": "DEPLOY_AGENT_LAB_KUBECONFIG",
    "namespace": "DEPLOY_AGENT_LAB_SHADOW_NAMESPACE",
    "apply_script": "DEPLOY_AGENT_LAB_SHADOW_APPLY_SCRIPT",
    "api_repository": "DEPLOY_AGENT_LAB_SHADOW_API_REPOSITORY",
    "cloud_migrate_repository": "DEPLOY_AGENT_LAB_SHADOW_CLOUD_MIGRATE_REPOSITORY",
}

CHECK_IDENTITY = "shadow_identity"
CHECK_IMAGES_PUSHED = "images_pushed"
CHECK_COMPANION_IMAGES = "companion_images"
CHECK_OVERLAY_APPLIED = "overlay_applied"
CHECK_PIN_READBACK = "runtime_pin_readback"
CHECK_ROLL_FAILED = "shadow_roll"

#: ``(argv, timeout=..., cwd=..., extra_env=...) -> CompletedProcess``. Returns the
#: process whatever its exit code; raises only for a timeout or a start failure.
RunCommand = Callable[..., "subprocess.CompletedProcess[str]"]
#: ``(destination) -> the 40-char commit of the overlay source archived into it``.
ArchiveOverlay = Callable[[Path], str]


class ShadowStepError(Exception):
    """A step of the roll failed; carries the check that names it."""

    def __init__(self, name: str, evidence: str) -> None:
        super().__init__(f"{name}: {evidence}")
        self.name = name
        self.evidence = evidence


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit] + "..."


def _tag_of(image: str) -> str:
    return image.rsplit(":", 1)[-1]


def _tag_sort_key(tag: str) -> tuple[str, str]:
    match = _TAG_RE.match(tag)
    if match is None:
        msg = f"tag {tag!r} is not <stamp>-<sha8>"
        raise ValueError(msg)
    return (match.group(1), match.group(2) or "00")


def newest_stamped_tag(tags: Sequence[str]) -> str | None:
    """The newest ``<stamp>-<sha8>`` tag among ``tags``, or ``None``.

    Tags of any other shape (``latest``, a bare sha) are ignored rather than
    ranked: a lineage this function cannot read is not one to pin a lane to.
    """
    stamped = [tag for tag in tags if _TAG_RE.match(tag)]
    if not stamped:
        return None
    return max(stamped, key=_tag_sort_key)


class HandlerLabShadowRoll:
    """Run one shadow roll and return its checks. ``handle`` never raises."""

    def __init__(self, *, run: RunCommand, archive_overlay: ArchiveOverlay) -> None:
        self._run = run
        self._archive_overlay = archive_overlay

    @property
    def handler_type(self) -> EnumHandlerType:
        """Infrastructure handler over Docker, the lab registry and the lab cluster."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Side-effecting: pushes images and applies a Kubernetes overlay."""
        return EnumHandlerTypeCategory.EFFECT

    def handle(self, request: ModelLabShadowRollRequest) -> ModelLabShadowRollResult:
        started_at = _utc_now_iso()
        checks: list[ModelLabShadowRollCheck] = []
        try:
            self._steps(request, checks)
        except ShadowStepError as error:
            checks.append(
                ModelLabShadowRollCheck(
                    name=error.name, ok=False, evidence=error.evidence
                )
            )
            logger.exception(
                "lab shadow roll FAILED for omnibase_infra %s at %s: %s "
                "friction_type=lab_shadow_roll_failed (the Docker roll is unaffected)",
                request.sha,
                error.name,
                error.evidence,
            )
        except Exception as error:
            checks.append(
                ModelLabShadowRollCheck(
                    name=CHECK_ROLL_FAILED,
                    ok=False,
                    evidence=(
                        f"omnibase_infra {request.sha}: the roll raised "
                        f"{type(error).__name__}: {_truncate(str(error))}"
                    ),
                )
            )
            logger.exception(
                "lab shadow roll for %s raised past its steps "
                "friction_type=lab_shadow_roll_failed",
                request.sha,
            )
        else:
            logger.info(
                "lab shadow roll for omnibase_infra %s succeeded: %d checks passed",
                request.sha,
                len(checks),
            )
        return ModelLabShadowRollResult(
            sha=request.sha, started_at=started_at, checks=tuple(checks)
        )

    # -- the steps ----------------------------------------------------------
    def _steps(
        self, request: ModelLabShadowRollRequest, checks: list[ModelLabShadowRollCheck]
    ) -> None:
        sha = request.sha
        kubeconfig = request.kubeconfig
        unset = [
            variable
            for field, variable in SETTING_VARIABLES.items()
            if not getattr(request, field)
        ]
        if unset:
            raise ShadowStepError(
                CHECK_IDENTITY,
                f"omnibase_infra {sha}: the shadow roll is not configured: "
                f"{', '.join(unset)} unset. With no deploy identity the agent "
                "applies nothing; the identity is declared in the overlay source "
                "and is created on the operator's approval.",
            )
        if kubeconfig is None or not kubeconfig.is_file():
            raise ShadowStepError(
                CHECK_IDENTITY,
                f"omnibase_infra {sha}: {SETTING_VARIABLES['kubeconfig']} names "
                f"{kubeconfig}, which is not a file; nothing was applied.",
            )
        checks.append(
            ModelLabShadowRollCheck(
                name=CHECK_IDENTITY,
                ok=True,
                evidence=(
                    f"omnibase_infra {sha}: deploy kubeconfig present at {kubeconfig}, "
                    f"target namespace {request.namespace}"
                ),
            )
        )
        if request.capture_error or not request.runtime_image:
            raise ShadowStepError(
                CHECK_IMAGES_PUSHED,
                f"omnibase_infra {sha}: the Docker roll's capture pinned no images "
                f"({request.capture_error or 'empty runtime image'}); nothing to push.",
            )
        if request.capture_sha != sha:
            raise ShadowStepError(
                CHECK_IMAGES_PUSHED,
                f"omnibase_infra {sha}: the capture is for {request.capture_sha}; "
                "refusing to push another job's build under this sha.",
            )

        pulls = self._push_images(request)
        checks.append(
            ModelLabShadowRollCheck(
                name=CHECK_IMAGES_PUSHED,
                ok=True,
                evidence=(
                    f"omnibase_infra {sha}: pushed {pulls['runtime']} and "
                    f"{pulls['infra_migrate']} to {request.push_registry}"
                ),
            )
        )

        api_tag = self._newest_registry_tag(request, request.api_repository)
        cloud_tag = self._newest_registry_tag(request, request.cloud_migrate_repository)
        pulls["api"] = f"{request.pull_registry}/{request.api_repository}:{api_tag}"
        pulls["cloud_migrate"] = (
            f"{request.pull_registry}/{request.cloud_migrate_repository}:{cloud_tag}"
        )
        checks.append(
            ModelLabShadowRollCheck(
                name=CHECK_COMPANION_IMAGES,
                ok=True,
                evidence=(
                    f"omnibase_infra {sha}: carried forward onex-api {api_tag} and "
                    f"cloud-migrate {cloud_tag}, the newest tags in the registry; "
                    "this roll does not build them"
                ),
            )
        )

        overlay_sha = self._apply(request, pulls)
        checks.append(
            ModelLabShadowRollCheck(
                name=CHECK_OVERLAY_APPLIED,
                ok=True,
                evidence=(
                    f"omnibase_infra {sha}: the apply script (--namespaced-only) "
                    f"exited 0 into {request.namespace} (overlay source "
                    f"{overlay_sha[:12]}), every Deployment rolled out and both "
                    "migrate bundles completed; runtime pinned to "
                    f"{_tag_of(pulls['runtime'])}"
                ),
            )
        )

        live = self._read_runtime_image(request)
        if live != pulls["runtime"]:
            raise ShadowStepError(
                CHECK_PIN_READBACK,
                f"omnibase_infra {sha}: {RUNTIME_DEPLOYMENT} runs {live!r}, "
                f"expected {pulls['runtime']!r}",
            )
        checks.append(
            ModelLabShadowRollCheck(
                name=CHECK_PIN_READBACK,
                ok=True,
                evidence=(
                    f"omnibase_infra {sha}: {request.namespace}/{RUNTIME_DEPLOYMENT} "
                    f"runs {live}"
                ),
            )
        )

    def _checked(
        self, argv: Sequence[str], *, step: str, what: str, **kwargs: object
    ) -> str:
        """Run ``argv``; a non-zero exit, a timeout or a start failure is a failed step."""
        try:
            done = self._run(list(argv), **kwargs)
        except subprocess.TimeoutExpired as exc:
            raise ShadowStepError(
                step, f"{what} did not finish inside {exc.timeout}s"
            ) from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise ShadowStepError(
                step, f"{what} could not run: {_truncate(str(exc))}"
            ) from exc
        if done.returncode != 0:
            raise ShadowStepError(
                step,
                f"{what} exited {done.returncode}: "
                f"{_truncate(str(done.stderr or done.stdout or ''))}",
            )
        return str(done.stdout or "")

    def _push_images(self, request: ModelLabShadowRollRequest) -> dict[str, str]:
        pairs = {
            "runtime": request.runtime_image,
            "infra_migrate": request.infra_migrate_image,
        }
        pulls: dict[str, str] = {}
        for key, local in pairs.items():
            repository = local.rsplit(":", 1)[0]
            tag = _tag_of(local)
            remote = f"{request.push_registry}/{repository}:{tag}"
            what = f"omnibase_infra {request.sha}: pushing {local} to {request.push_registry}"
            self._checked(
                ["docker", "tag", local, remote],
                step=CHECK_IMAGES_PUSHED,
                what=what,
                timeout=request.command_timeout_seconds,
            )
            self._checked(
                ["docker", "push", remote],
                step=CHECK_IMAGES_PUSHED,
                what=what,
                timeout=request.push_timeout_seconds,
            )
            pulls[key] = f"{request.pull_registry}/{repository}:{tag}"
        return pulls

    def _newest_registry_tag(
        self, request: ModelLabShadowRollRequest, repository: str
    ) -> str:
        url = f"http://{request.push_registry}/v2/{repository}/tags/list"
        out = self._checked(
            ["curl", "-fsS", "--max-time", "20", url],
            step=CHECK_COMPANION_IMAGES,
            what=f"omnibase_infra {request.sha}: reading the tags of {repository} at {url}",
            timeout=request.command_timeout_seconds,
        )
        try:
            tags = json.loads(out).get("tags") or []
        except (ValueError, AttributeError) as exc:
            raise ShadowStepError(
                CHECK_COMPANION_IMAGES,
                f"omnibase_infra {request.sha}: the tag list of {repository} is not "
                f"JSON: {_truncate(out)}",
            ) from exc
        newest = newest_stamped_tag(tags)
        if newest is None:
            raise ShadowStepError(
                CHECK_COMPANION_IMAGES,
                f"omnibase_infra {request.sha}: {repository} has no <stamp>-<sha8> "
                f"tag in the registry (tags: {tags}); a companion image is never "
                "guessed.",
            )
        return newest

    def _apply(
        self, request: ModelLabShadowRollRequest, pulls: Mapping[str, str]
    ) -> str:
        # The archived tree and the apply's work directory both end up holding
        # rendered credential files (the overlay's secret render writes into the
        # tree; the script preserves the running database and cache credentials
        # into its work directory). Neither outlives the roll.
        request.work_dir.mkdir(parents=True, exist_ok=True)
        tree = request.work_dir / "shadow-source"
        work = Path(tempfile.mkdtemp(prefix="shadow-apply-", dir=request.work_dir))
        try:
            return self._apply_in(request, pulls, tree=tree, work=work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(tree, ignore_errors=True)

    def _apply_in(
        self,
        request: ModelLabShadowRollRequest,
        pulls: Mapping[str, str],
        *,
        tree: Path,
        work: Path,
    ) -> str:
        sha = request.sha
        try:
            overlay_sha = self._archive_overlay(tree)
        except Exception as exc:
            raise ShadowStepError(
                CHECK_OVERLAY_APPLIED,
                f"omnibase_infra {sha}: archiving the overlay source failed: "
                f"{_truncate(str(exc))}",
            ) from exc
        script = tree / request.apply_script
        if not script.is_file():
            raise ShadowStepError(
                CHECK_OVERLAY_APPLIED,
                f"omnibase_infra {sha}: overlay source {overlay_sha[:12]} has no "
                f"{request.apply_script}",
            )
        argv = [
            "bash",
            str(script),
            "--tier",
            "shared",
            "--namespace",
            request.namespace,
            "--namespaced-only",
            "--runtime-image",
            pulls["runtime"],
            "--api-image",
            pulls["api"],
            "--infra-migrate-image",
            pulls["infra_migrate"],
            "--cloud-migrate-image",
            pulls["cloud_migrate"],
        ]
        self._checked(
            argv,
            step=CHECK_OVERLAY_APPLIED,
            what=f"omnibase_infra {sha}: the apply script",
            timeout=request.budget_seconds,
            cwd=tree,
            extra_env={
                "KUBECONFIG": str(request.kubeconfig),
                "LAB_WORK_DIR": str(work),
            },
        )
        return overlay_sha

    def _read_runtime_image(self, request: ModelLabShadowRollRequest) -> str:
        out = self._checked(
            [
                "kubectl",
                "get",
                f"deploy/{RUNTIME_DEPLOYMENT}",
                "-n",
                request.namespace,
                "-o",
                "jsonpath={.spec.template.spec.containers[0].image}",
            ],
            step=CHECK_PIN_READBACK,
            what=f"reading the live {RUNTIME_DEPLOYMENT} image",
            timeout=request.command_timeout_seconds,
            extra_env={"KUBECONFIG": str(request.kubeconfig)},
        )
        return out.strip()


def build_lab_shadow_roll_handler(
    *, run: RunCommand, archive_overlay: ArchiveOverlay
) -> HandlerLabShadowRoll:
    """The one place the handler is built from its two ports."""
    return HandlerLabShadowRoll(run=run, archive_overlay=archive_overlay)


def roll_lab_shadow(
    *,
    run: RunCommand,
    archive_overlay: ArchiveOverlay,
    request: ModelLabShadowRollRequest,
) -> ModelLabShadowRollResult:
    """The deploy agent's one entry: run one roll."""
    return build_lab_shadow_roll_handler(
        run=run, archive_overlay=archive_overlay
    ).handle(request)

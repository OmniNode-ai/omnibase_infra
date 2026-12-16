# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab build attest: push under the configured repository prefix and one attestation per merge tag (OMN-27641)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_lab_build_attest import HandlerLabBuildAttest
from omnibase_infra.models.model_lab_build_attest_request import (
    ModelLabBuildAttestRequest,
)

DIGEST = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
TAG = "20261215T140000Z-0a1b2c3d"
STORE_KEY = "REGISTRY_TOKEN"
PROVENANCE = {
    "build_source": "workspace",
    "build_time": "2026-12-15T14:00:00Z",
    "infra_vcs_ref": "0a1b2c3d" + "0" * 32,
    "per_repo_vcs_provenance": {
        "siblings": {
            "omnimarket": {
                "vcs_ref": "f" * 40,
                "vcs_dirty": False,
                "vcs_branch": "dev",
            }
        }
    },
}


class FakeRegistry:
    """Answers the handler's commands; records every argv."""

    def __init__(self, *, existing: str | None = None, local: str = DIGEST) -> None:
        self.existing = existing
        self.local = local
        self.calls: list[list[str]] = []

    def __call__(
        self, argv: list[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        out = ""
        if argv[:2] == ["docker", "push"]:
            self.existing = self.local
        elif argv[:3] == ["docker", "image", "inspect"]:
            out = json.dumps(
                [f"reg.example:5000/merge-builds/omninode-runtime@{self.local}"]
            )
        elif argv[0] == "curl":
            if self.existing is None:
                return subprocess.CompletedProcess(argv, 22, "", "404")
            out = f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {self.existing}\r\n"
        return subprocess.CompletedProcess(argv, 0, out, "")

    def pushes(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["docker", "push"]]


def _request(
    tmp_path: Path, *, lane_health_ok: bool = True
) -> ModelLabBuildAttestRequest:
    return ModelLabBuildAttestRequest(
        tag=TAG,
        images={"omninode-runtime": "omninode-runtime:dev-lock"},
        provenance=PROVENANCE,
        push_registry="reg.example:5000",
        repository_prefix="merge-builds",
        attestation_dir=tmp_path,
        lane_health_ok=lane_health_ok,
    )


@pytest.mark.unit
@pytest.mark.parametrize("lane_health_ok", [True, False])
def test_ac1_push_and_one_attestation_whatever_the_lane_health(
    tmp_path: Path, lane_health_ok: bool
) -> None:
    run = FakeRegistry()
    result = HandlerLabBuildAttest(run=run).handle(
        _request(tmp_path, lane_health_ok=lane_health_ok)
    )
    assert result.ok, result.evidence
    assert len(run.pushes()) == 1
    assert (
        run.pushes()[0][-1] == f"reg.example:5000/merge-builds/omninode-runtime:{TAG}"
    )
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert set(record) == {"tag", "revision_vector", "digests", "built_at"}
    assert record["tag"] == TAG
    assert record["digests"] == {"omninode-runtime": DIGEST}
    assert record["revision_vector"]["omnimarket"] == "f" * 40
    assert record["revision_vector"]["omnibase_infra"] == PROVENANCE["infra_vcs_ref"]


@pytest.mark.unit
def test_ac4_same_digest_is_a_recorded_noop(tmp_path: Path) -> None:
    run = FakeRegistry(existing=DIGEST)
    result = HandlerLabBuildAttest(run=run).handle(_request(tmp_path))
    assert result.ok, result.evidence
    assert result.noop is True
    assert run.pushes() == []
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.unit
def test_ac4_different_digest_is_refused_and_never_overwritten(tmp_path: Path) -> None:
    run = FakeRegistry(existing=OTHER, local=DIGEST)
    result = HandlerLabBuildAttest(run=run).handle(_request(tmp_path))
    assert not result.ok
    assert run.pushes() == []
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.unit
def test_dirty_vendored_sibling_is_refused(tmp_path: Path) -> None:
    dirty = json.loads(json.dumps(PROVENANCE))
    dirty["per_repo_vcs_provenance"]["siblings"]["omnimarket"]["vcs_dirty"] = True
    request = _request(tmp_path).model_copy(update={"provenance": dirty})
    run = FakeRegistry()
    result = HandlerLabBuildAttest(run=run).handle(request)
    assert not result.ok
    assert run.pushes() == []


class OciRegistry(FakeRegistry):
    """A registry holding OCI manifests: a read that does not accept the OCI type is a 404."""

    def __call__(
        self, argv: list[str], **kw: object
    ) -> subprocess.CompletedProcess[str]:
        if argv[0] == "curl" and (
            "Accept: application/vnd.oci.image.manifest.v1+json" not in argv
        ):
            self.calls.append(list(argv))
            return subprocess.CompletedProcess(argv, 22, "", "404")
        return super().__call__(argv, **kw)


@pytest.mark.unit
def test_ac4_an_existing_oci_tag_with_another_digest_is_refused(tmp_path: Path) -> None:
    """The containerd image store pushes OCI manifests; the digest read must accept them."""
    run = OciRegistry(existing=OTHER)
    result = HandlerLabBuildAttest(run=run).handle(_request(tmp_path))
    assert not result.ok
    assert run.pushes() == []
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.unit
def test_ac1_an_oci_push_is_attested_with_its_digest(tmp_path: Path) -> None:
    run = OciRegistry()
    result = HandlerLabBuildAttest(run=run).handle(_request(tmp_path))
    assert result.ok, result.evidence
    assert len(run.pushes()) == 1
    record = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert record["digests"] == {"omninode-runtime": DIGEST}


class FakeAuthRegistry(FakeRegistry):
    """Like FakeRegistry but records (argv, kwargs) for every call."""

    def __init__(
        self,
        *,
        existing: str | None = None,
        local: str = DIGEST,
        login_rc: int = 0,
    ) -> None:
        super().__init__(existing=existing, local=local)
        self.login_rc = login_rc
        self.recorded: list[tuple[list[str], dict[str, object]]] = []

    def __call__(
        self, argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        self.recorded.append((list(argv), dict(kwargs)))
        self.calls.append(list(argv))
        out = ""
        if argv[:2] == ["docker", "login"]:
            if self.login_rc != 0:
                return subprocess.CompletedProcess(
                    argv, self.login_rc, "", "unauthorized"
                )
            return subprocess.CompletedProcess(argv, 0, "Login Succeeded\n", "")
        elif argv[:2] == ["docker", "push"]:
            self.existing = self.local
        elif argv[:3] == ["docker", "image", "inspect"]:
            out = json.dumps(
                [f"reg.example:5000/merge-builds/omninode-runtime@{self.local}"]
            )
        elif argv[0] == "curl":
            if self.existing is None:
                return subprocess.CompletedProcess(argv, 22, "", "404")
            out = f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {self.existing}\r\n"
        return subprocess.CompletedProcess(argv, 0, out, "")

    def logins(self) -> list[tuple[list[str], dict[str, object]]]:
        return [(a, k) for a, k in self.recorded if a[:2] == ["docker", "login"]]

    def curls(self) -> list[tuple[list[str], dict[str, object]]]:
        return [(a, k) for a, k in self.recorded if a[0] == "curl"]


def _auth_request(
    tmp_path: Path,
    *,
    push_username: str = "ci-bot",
    push_secret_key: str = STORE_KEY,
    lane_health_ok: bool = True,
) -> ModelLabBuildAttestRequest:
    return ModelLabBuildAttestRequest(
        tag=TAG,
        images={"omninode-runtime": "omninode-runtime:dev-lock"},
        provenance=PROVENANCE,
        push_registry="reg.example:5000",
        repository_prefix="merge-builds",
        attestation_dir=tmp_path,
        lane_health_ok=lane_health_ok,
        push_username=push_username,
        push_secret_key=push_secret_key,
    )


def _read_secret(key: str) -> str:
    assert key == "REGISTRY_TOKEN"
    return "s3cr3t-t0k3n"


@pytest.mark.unit
def test_authenticated_push_logs_in_by_stdin_and_never_argv(
    tmp_path: Path,
) -> None:
    run = FakeAuthRegistry()
    result = HandlerLabBuildAttest(run=run, read_secret=_read_secret).handle(
        _auth_request(tmp_path)
    )
    assert result.ok, result.evidence

    # Login happened exactly once, before any push
    logins = run.logins()
    assert len(logins) == 1
    login_argv, login_kwargs = logins[0]
    assert login_argv == [
        "docker",
        "login",
        "reg.example:5000",
        "-u",
        "ci-bot",
        "--password-stdin",
    ]
    assert login_kwargs.get("input") == "s3cr3t-t0k3n"

    # Login argv precedes push argv
    login_idx = next(
        i for i, (a, _) in enumerate(run.recorded) if a[:2] == ["docker", "login"]
    )
    push_idx = next(
        i for i, (a, _) in enumerate(run.recorded) if a[:2] == ["docker", "push"]
    )
    assert login_idx < push_idx

    # Secret never appears in any argv
    for argv, _ in run.recorded:
        assert "s3cr3t-t0k3n" not in " ".join(argv)

    # Secret never appears in evidence
    assert "s3cr3t-t0k3n" not in result.evidence

    # Secret never appears in attestation file
    for f in tmp_path.glob("*.json"):
        assert "s3cr3t-t0k3n" not in f.read_text()


@pytest.mark.unit
def test_authenticated_digest_read_carries_credentials_on_stdin_only(
    tmp_path: Path,
) -> None:
    run = FakeAuthRegistry()
    result = HandlerLabBuildAttest(run=run, read_secret=_read_secret).handle(
        _auth_request(tmp_path)
    )
    assert result.ok, result.evidence

    curls = run.curls()
    assert len(curls) >= 1
    for argv, kwargs in curls:
        # curl uses -K - to read config from stdin
        assert "-K" in argv
        assert "-" in argv
        # Credentials passed via stdin config, not argv
        stdin_input = kwargs.get("input", "")
        assert 'user = "ci-bot:s3cr3t-t0k3n"' in stdin_input
        # Secret not in argv
        assert "s3cr3t-t0k3n" not in " ".join(argv)


@pytest.mark.unit
def test_failed_login_pushes_nothing_and_attests_nothing(
    tmp_path: Path,
) -> None:
    run = FakeAuthRegistry(login_rc=1)
    result = HandlerLabBuildAttest(run=run, read_secret=_read_secret).handle(
        _auth_request(tmp_path)
    )
    assert not result.ok
    # No push calls
    assert len(run.pushes()) == 0
    # No attestation file
    assert list(tmp_path.glob("*.json")) == []
    # Evidence does not leak the secret
    assert "s3cr3t-t0k3n" not in result.evidence


@pytest.mark.unit
def test_anonymous_request_never_logs_in(tmp_path: Path) -> None:
    run = FakeAuthRegistry()
    result = HandlerLabBuildAttest(run=run, read_secret=_read_secret).handle(
        _request(tmp_path)
    )
    assert result.ok, result.evidence
    # No docker login at all
    assert len(run.logins()) == 0
    # No curl input kwarg (anonymous)
    for argv, kwargs in run.curls():
        assert "input" not in kwargs or kwargs["input"] is None

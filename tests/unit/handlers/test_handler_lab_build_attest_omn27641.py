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

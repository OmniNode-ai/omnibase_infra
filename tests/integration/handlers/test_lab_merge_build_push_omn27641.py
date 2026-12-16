# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The merge build an integration-lane job leaves is pushed and attested (OMN-27641).

Under OMN-27238 a merge to dev rebuilds the integration lane, not the pinned dev lane.
This drives the deploy agent's seam (``LabShadowRollRuntime.build_pushed``) with the
node contract read from disk, the real ``HandlerLabBuildAttest`` and the host's
settings shape: the golden chain sees one push of the image the integration lane
built, under the configured prefix, and one attestation file; the error chain sees a
lane the host names no image for push nothing and write nothing. Docker and the
registry are answered by a scripted runner.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_infra.nodes.node_lab_shadow_roll_effect import (
    runtime_lab_shadow_roll as runtime_mod,
)

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SHA = "1f2e3d4c" + "b" * 32
_PREFIX = "merge-builds"
_INTEGRATION_IMAGE = "integration-runtime:latest"
_SOURCES = f"pinned=pinned-runtime:latest,integration={_INTEGRATION_IMAGE}"
_DIGEST = "sha256:" + "c" * 64
_OCI_MANIFEST = "Accept: application/vnd.oci.image.manifest.v1+json"
_PROVENANCE = {
    "build_time": "2026-12-15T21:00:00Z",
    "infra_vcs_ref": _SHA,
    "per_repo_vcs_provenance": {
        "siblings": {"omnimarket": {"vcs_ref": "d" * 40, "vcs_dirty": False}}
    },
}


class _SyncPool:
    def submit(self, fn: Callable[..., object], *args: object) -> None:
        fn(*args)

    def shutdown(self, wait: bool = False) -> None:
        return None


class _Registry:
    """Docker and an OCI registry, scripted: empty until a push, then the pushed digest."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.pushed = False

    def _run(
        self, argv: Sequence[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        args = list(argv)
        self.calls.append(args)
        out = ""
        if args[:2] == ["docker", "push"]:
            self.pushed = True
        elif args[:2] == ["docker", "run"]:
            out = json.dumps(_PROVENANCE)
        elif args[0] == "curl":
            # The lab registry holds OCI manifests (a containerd image store pushes
            # them) and answers a read that does not accept that type with a 404.
            if not self.pushed or _OCI_MANIFEST not in args:
                return subprocess.CompletedProcess(args, 22, "", "404")
            out = f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {_DIGEST}\r\n"
        return subprocess.CompletedProcess(args, 0, out, "")


def _build_pushed(tmp_path: Path, lane: str) -> _Registry:
    registry = _Registry()
    runtime = runtime_mod.LabShadowRollRuntime(
        lambda: registry,
        state_dir=tmp_path,
        repo_root=_REPO_ROOT,
        env={
            "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": _PREFIX,
            "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": _SOURCES,
        },
        queue=SimpleNamespace(handle=lambda r: None, shutdown=lambda: None),
    )
    vars(runtime)["_attest_pool"] = _SyncPool()
    agent = SimpleNamespace(
        _current_git_sha=_SHA, _lab_overlay_applier=lambda: registry
    )
    cmd = SimpleNamespace(correlation_id="cid", pinned_images={}, runtime_lane=lane)
    runtime.build_pushed(agent, cmd)
    return registry


def test_golden_chain_pushes_the_integration_lane_build(tmp_path: Path) -> None:
    registry = _build_pushed(tmp_path, "integration")

    tags = [c for c in registry.calls if c[:2] == ["docker", "tag"]]
    assert tags[0][2] == _INTEGRATION_IMAGE
    pushes = [c for c in registry.calls if c[:2] == ["docker", "push"]]
    assert len(pushes) == 1
    assert f"/{_PREFIX}/omninode-runtime:" in pushes[0][2]
    assert pushes[0][2].endswith(_SHA[:8])
    files = list((tmp_path / "lab-attestations").glob("*.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record["digests"] == {"omninode-runtime": _DIGEST}
    assert record["revision_vector"]["omnibase_infra"] == _SHA


def test_error_chain_a_lane_with_no_declared_image_pushes_nothing(
    tmp_path: Path,
) -> None:
    registry = _build_pushed(tmp_path, "unnamed")

    assert registry.calls == []
    assert not (tmp_path / "lab-attestations").exists()

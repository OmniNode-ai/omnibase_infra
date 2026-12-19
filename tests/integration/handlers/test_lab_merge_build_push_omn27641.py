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
_OVERLAY_REVISION = "e" * 40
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

    def __init__(self, *, fail_build: str = "") -> None:
        self.calls: list[list[str]] = []
        self.pushed = False
        self.fail_build = fail_build
        self.repo_dir = Path("/merged-tree")
        self.env: dict[str, str] = {}
        self.stdin: list[tuple[str, str]] = []
        self.login_exit = 0

    def _runner(
        self, argv: Sequence[str], **kw: object
    ) -> subprocess.CompletedProcess[str]:
        """The applier's own runner: carries stdin, which the push secret travels on."""
        args = list(argv)
        self.stdin.append((args[0] + " " + args[1], str(kw.get("input", ""))))
        if args[:2] == ["docker", "login"]:
            self.calls.append(args)
            return subprocess.CompletedProcess(args, self.login_exit, "", "")
        kw.pop("input", None)
        return self._run(args)

    def build_and_import(self, *, tree: Path, dockerfile: str, **kw: object) -> None:
        """The capture's recipe: one docker build of the migrate bundle."""
        target = str(kw["target"])
        self.calls.append(["docker", "build", "-f", dockerfile, "-t", target])
        if self.fail_build == "migrate" or (
            self.fail_build == "cloud-migrate"
            and target.startswith("omninode-cloud-migrate:")
        ):
            raise subprocess.CalledProcessError(1, "docker build")

    def archive_overlay(self, destination: Path) -> str:
        destination.mkdir(parents=True, exist_ok=True)
        return _OVERLAY_REVISION

    def _run(
        self, argv: Sequence[str], **_: object
    ) -> subprocess.CompletedProcess[str]:
        args = list(argv)
        self.calls.append(args)
        out = ""
        if args[:2] == ["docker", "build"] and self.fail_build == "api":
            return subprocess.CompletedProcess(args, 1, "", "api build broke")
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


def _build_pushed(
    tmp_path: Path,
    lane: str,
    fail_build: str = "",
    extra_env: dict[str, str] | None = None,
    login_exit: int = 0,
) -> _Registry:
    registry = _Registry(fail_build=fail_build)
    registry.login_exit = login_exit
    runtime = runtime_mod.LabShadowRollRuntime(
        lambda: registry,
        state_dir=tmp_path,
        repo_root=_REPO_ROOT,
        env={
            "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": _PREFIX,
            "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": _SOURCES,
            **(extra_env or {}),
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
    pushes = [c[2] for c in registry.calls if c[:2] == ["docker", "push"]]
    assert len(pushes) == 4
    for name in (
        "omninode-runtime",
        "infra-migrate",
        "onex-api",
        "omninode-cloud-migrate",
    ):
        assert any(f"/{_PREFIX}/{name}:" in p and p.endswith(_SHA[:8]) for p in pushes)
    files = list((tmp_path / "lab-attestations").glob("*.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record["digests"] == {
        "omninode-runtime": _DIGEST,
        "infra-migrate": _DIGEST,
        "onex-api": _DIGEST,
        "omninode-cloud-migrate": _DIGEST,
    }
    assert record["revision_vector"]["omnibase_infra"] == _SHA


def test_error_chain_a_lane_with_no_declared_image_pushes_nothing(
    tmp_path: Path,
) -> None:
    registry = _build_pushed(tmp_path, "unnamed")

    assert registry.calls == []
    assert not (tmp_path / "lab-attestations").exists()


def test_golden_chain_builds_the_api_from_the_runtime_just_built(
    tmp_path: Path,
) -> None:
    registry = _build_pushed(tmp_path, "integration")

    builds = [c for c in registry.calls if c[:2] == ["docker", "build"]]
    migrate = [c for c in builds if "docker/Dockerfile.migrate" in c]
    api = [c for c in builds if "docker/onex-api/Dockerfile" in c]
    assert len(migrate) == 2
    assert len(api) == 1
    runtime_local = next(c[3] for c in registry.calls if c[:2] == ["docker", "tag"])
    assert f"RUNTIME_IMAGE={runtime_local}" in api[0]


@pytest.mark.parametrize("failing", ["migrate", "cloud-migrate", "api"])
def test_error_chain_a_failed_companion_build_pushes_nothing(
    tmp_path: Path, failing: str
) -> None:
    registry = _build_pushed(tmp_path, "integration", fail_build=failing)

    assert [c for c in registry.calls if c[:2] == ["docker", "push"]] == []
    assert not list((tmp_path / "lab-attestations").glob("*.json"))


_PUSH_SECRET = "s3cret-push-value"
_AUTH_ENV = {
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER": "pusher",
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY": "LAB_REGISTRY_PUSH_SECRET",
    "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET": _PUSH_SECRET,
}


def test_golden_chain_logs_in_before_the_push_and_keeps_the_secret_off_argv(
    tmp_path: Path,
) -> None:
    registry = _build_pushed(tmp_path, "integration", extra_env=_AUTH_ENV)

    kinds = [tuple(c[:2]) for c in registry.calls]
    assert kinds.index(("docker", "login")) < kinds.index(("docker", "push"))
    assert not any(_PUSH_SECRET in part for c in registry.calls for part in c)
    assert ("docker login", _PUSH_SECRET) in registry.stdin
    assert len(list((tmp_path / "lab-attestations").glob("*.json"))) == 1
    for path in (tmp_path / "lab-attestations").glob("*.json"):
        assert _PUSH_SECRET not in path.read_text()


def test_error_chain_a_refused_login_pushes_nothing(tmp_path: Path) -> None:
    registry = _build_pushed(tmp_path, "integration", extra_env=_AUTH_ENV, login_exit=1)

    assert [c for c in registry.calls if c[:2] == ["docker", "push"]] == []
    assert not list((tmp_path / "lab-attestations").glob("*.json"))

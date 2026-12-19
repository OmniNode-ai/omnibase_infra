# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27641 -- the build step pushes and attests, whatever the lane's health says.

AC1: with the build succeeded the image is pushed once under the configured prefix and one
attestation is written, and the call comes before the health verdict can matter. The build
pushed is any lab lane's, the integration lane's included, and it is the image that lane built.
AC6: a passing Docker dev job submits no shadow roll.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.executor import load_dev_boot_guard

_RUNTIME = load_dev_boot_guard(
    "nodes.node_lab_shadow_roll_effect.runtime_lab_shadow_roll"
)
_RUNTIME.load_siblings()
LabShadowRollRuntime = _RUNTIME.LabShadowRollRuntime

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SHA = "0a1b2c3d" + "e" * 32
STAMP = "20261215T150000Z"
TAG = f"{STAMP}-{SHA[:8]}"
PREFIX = "merge-builds"
SOURCE = "lane-b-runtime:latest"
SOURCES = f"lane-a=lane-a-runtime:latest, lane-b={SOURCE}"
DIGEST = "sha256:" + "a" * 64
PROVENANCE = {
    "build_time": "2026-12-15T15:00:00Z",
    "infra_vcs_ref": SHA,
    "per_repo_vcs_provenance": {
        "siblings": {"omnimarket": {"vcs_ref": "f" * 40, "vcs_dirty": False}}
    },
}


class SyncPool:
    """Runs a submitted call at once, so the test reads the result on its own thread."""

    def submit(self, fn: Any, *args: Any) -> None:
        fn(*args)

    def shutdown(self, wait: bool = False) -> None:
        return None


class Applier:
    """The applier's runner, scripted: a registry that starts empty and keeps a push."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.pushed = False
        self.repo_dir = Path("/merged-tree")

    def build_and_import(self, **kwargs: Any) -> None:
        self.calls.append(["docker", "build", kwargs["dockerfile"], kwargs["target"]])

    def archive_overlay(self, destination: Path) -> str:
        destination.mkdir(parents=True, exist_ok=True)
        return "9" * 40

    def _run(self, argv: Any, **_: object) -> subprocess.CompletedProcess[str]:
        argv = list(argv)
        self.calls.append(argv)
        out = ""
        if argv[:2] == ["docker", "push"]:
            self.pushed = True
        elif argv[0] == "docker" and argv[1] == "run":
            out = json.dumps(PROVENANCE)
        elif argv[0] == "curl":
            if not self.pushed:
                return subprocess.CompletedProcess(argv, 22, "", "404")
            out = f"HTTP/1.1 200 OK\r\nDocker-Content-Digest: {DIGEST}\r\n"
        return subprocess.CompletedProcess(argv, 0, out, "")


def _runtime(tmp_path: Path, applier: Applier) -> Any:
    runtime = LabShadowRollRuntime(
        lambda: applier,
        state_dir=tmp_path,
        repo_root=REPO_ROOT,
        env={
            "DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": PREFIX,
            "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": SOURCES,
        },
        queue=SimpleNamespace(handle=lambda r: None, shutdown=lambda: None),
    )
    runtime._attest_pool = SyncPool()
    return runtime


def test_one_push_and_one_attestation_under_the_merge_build_prefix(
    tmp_path: Path,
) -> None:
    applier = Applier()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    pushes = [c for c in applier.calls if c[:2] == ["docker", "push"]]
    assert len(pushes) == 4
    assert any(p[2].endswith(f"/{PREFIX}/omninode-runtime:{TAG}") for p in pushes)
    assert any(p[2].endswith(f"/{PREFIX}/omninode-cloud-migrate:{TAG}") for p in pushes)
    files = sorted((tmp_path / "lab-attestations").glob("*.json"))
    assert [f.name for f in files] == [f"{TAG}.json"]
    record = json.loads(files[0].read_text())
    assert record == {
        "tag": TAG,
        "revision_vector": {"omnibase_infra": SHA, "omnimarket": "f" * 40},
        "digests": {
            "omninode-runtime": DIGEST,
            "infra-migrate": DIGEST,
            "onex-api": DIGEST,
            "omninode-cloud-migrate": DIGEST,
        },
        "built_at": "2026-12-15T15:00:00Z",
    }


def test_the_cloud_migrate_bundle_is_built_from_the_overlay_tree_under_the_merge_tag(
    tmp_path: Path,
) -> None:
    """OMN-27930: the lab roll resolves cloud-migrate to the roll's own tag, so the build pushes it."""
    applier = Applier()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    builds = [c for c in applier.calls if c[:2] == ["docker", "build"]]
    assert [
        "docker",
        "build",
        "docker/Dockerfile.migrate",
        "omninode-cloud-migrate:" + TAG,
    ] in builds


def test_a_failed_cloud_migrate_build_pushes_nothing(tmp_path: Path) -> None:
    """A tag without its migrate bundle is the tag a roll cannot apply: all four images or none."""

    class CloudMigrateFails(Applier):
        def build_and_import(self, **kwargs: Any) -> None:
            if str(kwargs["target"]).startswith("omninode-cloud-migrate:"):
                raise subprocess.SubprocessError("build failed")
            super().build_and_import(**kwargs)

    applier = CloudMigrateFails()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    assert not [c for c in applier.calls if c[:2] == ["docker", "push"]]
    assert not list((tmp_path / "lab-attestations").glob("*.json"))


def test_an_unset_prefix_pushes_nothing_and_raises_nothing(tmp_path: Path) -> None:
    applier = Applier()
    runtime = _runtime(tmp_path, applier)
    runtime._env = {}

    runtime.push_attest(SHA, STAMP)

    assert not [c for c in applier.calls if c[:2] == ["docker", "push"]]


def test_an_unreadable_provenance_pushes_nothing_and_raises_nothing(
    tmp_path: Path,
) -> None:
    class NoProvenance(Applier):
        def _run(self, argv: Any, **kw: object) -> subprocess.CompletedProcess[str]:
            if list(argv)[:2] == ["docker", "run"]:
                return subprocess.CompletedProcess(argv, 1, "", "no such file")
            return super()._run(argv, **kw)

    applier = NoProvenance()

    _runtime(tmp_path, applier).push_attest(SHA, STAMP)

    assert not [c for c in applier.calls if c[:2] == ["docker", "push"]]


def test_the_push_is_asked_for_after_the_build_and_before_the_health_verdict() -> None:
    source = Path(agent_mod.__file__).read_text(encoding="utf-8")
    run_deploy = source[source.index("def _run_deploy") :]
    push = run_deploy.index("self._shadow.build_pushed(self, cmd)")
    assert push < run_deploy.index("self.executor.verify(")
    assert run_deploy.index("self.executor.rebuild_scope(") < push


def test_the_agent_hands_the_build_to_the_push_with_the_dev_sha(
    tmp_path: Path,
) -> None:
    applier = Applier()
    agent = SimpleNamespace(
        _current_git_sha=SHA,
        _lab_overlay_applier=lambda: applier,
    )
    cmd = SimpleNamespace(
        correlation_id="cid-1", pinned_images=None, runtime_lane="lane-b"
    )

    _runtime(tmp_path, applier).build_pushed(agent, cmd)

    pushes = [c for c in applier.calls if c[:2] == ["docker", "push"]]
    assert len(pushes) == 4
    assert SHA[:8] in pushes[0][2]
    tags = [c for c in applier.calls if c[:2] == ["docker", "tag"]]
    assert tags[0][2] == SOURCE


def test_each_named_lane_pushes_the_image_it_built(tmp_path: Path) -> None:
    """OMN-27238 sends every dev merge to the integration lane; that build is pushed."""
    runtime = _runtime(tmp_path, Applier())

    assert _RUNTIME.merge_build_source(runtime._env, "lane-b", SHA) == (SHA, SOURCE)
    assert _RUNTIME.merge_build_source(runtime._env, "lane-a", SHA) == (
        SHA,
        "lane-a-runtime:latest",
    )


def test_an_unnamed_lane_a_short_sha_and_the_kill_switch_push_nothing(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, Applier())

    assert _RUNTIME.merge_build_source(runtime._env, "prod", SHA) is None
    assert _RUNTIME.merge_build_source(runtime._env, "lane-b", SHA[:12]) is None
    runtime._env = {
        "DEPLOY_AGENT_LAB_MERGE_BUILD_SOURCES": SOURCES,
        "DEPLOY_AGENT_LAB_OVERLAY": "off",
    }
    assert _RUNTIME.merge_build_source(runtime._env, "lane-b", SHA) is None
    runtime._env = {}
    assert _RUNTIME.merge_build_source(runtime._env, "lane-b", SHA) is None


def test_a_pinned_image_restore_pushes_nothing(tmp_path: Path) -> None:
    applier = Applier()
    agent = SimpleNamespace(
        _current_git_sha=SHA,
        _lab_overlay_applier=lambda: applier,
    )
    cmd = SimpleNamespace(
        correlation_id="cid-1", pinned_images={"a": "b"}, runtime_lane="dev"
    )

    _runtime(tmp_path, applier).build_pushed(agent, cmd)

    assert applier.calls == []


def test_a_passing_dev_job_submits_no_shadow_roll() -> None:
    submitted: list[object] = []
    fake = SimpleNamespace(
        job_store=SimpleNamespace(set_settling=lambda *a, **k: None),
        _build_onex_api_image=lambda *a, **k: "f" * 40,
        _deliver_onex_api_pin=lambda *a, **k: None,
        _publish_terminal=lambda *a, **k: None,
        _shadow=SimpleNamespace(submit=lambda *a: submitted.append(a)),
    )
    settle: Any = agent_mod.DeployAgent._settle_success

    settle(
        fake,
        SimpleNamespace(correlation_id="cid-1"),
        sha=SHA,
        stamp=STAMP,
        capture=None,
        facts=None,
    )

    assert submitted == []


class StdinApplier(Applier):
    """Records the stdin text each command was given."""

    def __init__(self) -> None:
        super().__init__()
        self.env: dict[str, str] = {}
        self.stdin: list[tuple[list[str], str | None]] = []

    def _runner(self, argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.stdin.append((list(argv), kwargs.get("input")))
        return super()._run(argv)


def test_a_push_identity_logs_in_by_stdin_before_every_push(tmp_path: Path) -> None:
    """The push secret reaches the registry login on stdin, never an argv."""
    applier = StdinApplier()
    store_value = "store-held-value"
    runtime = _runtime(tmp_path, applier)
    runtime._env = {
        **runtime._env,
        "DEPLOY_AGENT_LAB_REGISTRY_PUSH_USER": "merge-builder",
        "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET_KEY": "LAB_REGISTRY_PUSH_TOKEN",
        "DEPLOY_AGENT_LAB_REGISTRY_PUSH_SECRET": store_value,
    }

    runtime.push_attest(SHA, STAMP)

    logins = [c for c in applier.calls if c[:2] == ["docker", "login"]]
    assert len(logins) == 1
    assert (logins[0], store_value) in applier.stdin
    first_push = next(
        i for i, c in enumerate(applier.calls) if c[:2] == ["docker", "push"]
    )
    assert applier.calls.index(logins[0]) < first_push
    assert all(store_value not in " ".join(c) for c in applier.calls)
    assert len(list((tmp_path / "lab-attestations").glob("*.json"))) == 1

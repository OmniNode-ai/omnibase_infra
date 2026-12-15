# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27641 -- the build step pushes and attests, whatever the lane's health says.

AC1: with the build succeeded the image is pushed once under the configured prefix and one
attestation is written, and the call comes before the health verdict can matter.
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
        env={"DEPLOY_AGENT_LAB_MERGE_BUILD_PREFIX": PREFIX},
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
    assert len(pushes) == 1
    assert pushes[0][2].endswith(f"/{PREFIX}/omninode-runtime:{TAG}")
    files = sorted((tmp_path / "lab-attestations").glob("*.json"))
    assert [f.name for f in files] == [f"{TAG}.json"]
    record = json.loads(files[0].read_text())
    assert record == {
        "tag": TAG,
        "revision_vector": {"omnibase_infra": SHA, "omnimarket": "f" * 40},
        "digests": {"omninode-runtime": DIGEST},
        "built_at": "2026-12-15T15:00:00Z",
    }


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
        _resolve_lab_overlay_sha=lambda cmd, **kw: kw["sha"],
        _lab_overlay_applier=lambda: applier,
    )
    cmd = SimpleNamespace(correlation_id="cid-1", pinned_images=None)

    _runtime(tmp_path, applier).build_pushed(agent, cmd)

    pushes = [c for c in applier.calls if c[:2] == ["docker", "push"]]
    assert len(pushes) == 1
    assert SHA[:8] in pushes[0][2]


def test_a_pinned_image_restore_pushes_nothing(tmp_path: Path) -> None:
    applier = Applier()
    agent = SimpleNamespace(
        _current_git_sha=SHA,
        _resolve_lab_overlay_sha=lambda cmd, **kw: kw["sha"],
        _lab_overlay_applier=lambda: applier,
    )
    cmd = SimpleNamespace(correlation_id="cid-1", pinned_images={"a": "b"})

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

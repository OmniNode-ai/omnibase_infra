# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27318 AC4: an idle restore recreates the dev lane at the digests it last ran.

Measured 2026-12-11: the h201 agent ran ``agent/idle-restore`` (lane down after 30
failed health probes), built origin/dev e93d9094 and recreated ``omninode-runtime``
at 01:55:19Z. The restore now starts the image ids the lane's own containers last
ran, with no git checkout, no build and no pull; a lane with no readable last-run
image is left down and reported, never built from the clone.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent import executor as executor_mod
from deploy_agent.agent import DeployAgent
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.executor import lane_config_for
from deploy_agent.idle_converge import (
    IDLE_RESTORE_REQUESTER,
    EnumRuntimePresence,
    read_lane_presence,
    restore_command,
)
from deploy_agent.job_state import JobStore
from deploy_agent.routing import ModelLaneFlags

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 11, 1, 43, tzinfo=UTC)
MAIN = "omninode-runtime"
DEV = lane_config_for(EnumRuntimeLane.DEV)
MAIN_ONLY = DEV.model_copy(update={"disabled_services": frozenset({"runtime-effects"})})
RAN = "sha256:" + "a" * 64
CLONE_HEAD = "e93d9094" + "0" * 32  # origin/dev, ahead of the running build


def _cmd() -> Any:
    return restore_command().model_copy(update={"pinned_images": {MAIN: RAN}})


def _handler() -> Any:
    return executor_mod.load_dev_boot_guard()


def _docker(answers: dict[str, str]) -> Any:
    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        name = cmd[-1]
        if name not in answers:
            return subprocess.CompletedProcess(cmd, 1, "", f"No such object: {name}")
        return subprocess.CompletedProcess(cmd, 0, f"{answers[name]}\n", "")

    return run


class _Executor:
    """Records every executor call; any build or checkout is the failure."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.container_residue: list[object] = []
        self.sibling_source_refs: dict[str, str] = {}
        self.recreate_supervision: list[object] = []
        self.verify_recreate: list[object] = []
        self.oneshot_reruns: list[object] = []
        self.deps_convergence: list[object] = []
        self.compose_invocations: list[object] = []
        self.health_checks: list[object] = []
        self.cloud_migration_failure = ""

    def __getattr__(self, name: str) -> Any:
        def record(*args: object, **kwargs: object) -> Any:
            self.calls.append((name, args[0] if args else None))
            if name == "git_pull":
                return CLONE_HEAD
            return [] if name in ("rebuild_scope", "restore_pinned_images") else None

        return record

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def _agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last_ran: dict[str, str]
) -> DeployAgent:
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    monkeypatch.setattr(agent_mod, "publish_result", lambda payload, config: False)
    monkeypatch.setattr(agent_mod, "LAB_OVERLAY_ENABLED", False)
    monkeypatch.setattr(
        agent_mod, "publish_dev_tag_heartbeat", lambda payload, config: True
    )
    agent = DeployAgent(skip_self_update=True)
    agent.job_store = JobStore(tmp_path / "jobs")
    monkeypatch.setattr(agent, "executor", _Executor())
    monkeypatch.setattr(agent.job_store, "last_completed_at", lambda: None)
    agent._idle_converge_started_at = NOW - timedelta(hours=1)
    agent._idle_converge_now = lambda: NOW
    agent._idle_read_runtime_presence = lambda: read_lane_presence(
        MAIN_ONLY, run=_docker({MAIN: "exited unhealthy 30"})
    )
    monkeypatch.setattr(
        _handler(), "read_last_ran_images", lambda lane, **_kw: last_ran
    )

    def _spy(cmd: Any, *_a: Any, **_kw: Any) -> list[str]:
        agent.__dict__["executor"].calls.append(
            ("restore_pinned_images", dict(cmd.pinned_images))
        )
        return list(cmd.pinned_images)

    monkeypatch.setattr(
        sys.modules["omnibase_infra.handlers.handler_dev_boot_guard"],
        "restore_pinned_images",
        _spy,
    )
    agent._idle_read_running_ref = lambda repo: "c" * 40
    agent._idle_read_head_ref = lambda repo: CLONE_HEAD  # the clone is ahead
    agent._idle_read_dev_tags = lambda repo: None
    agent._idle_probe_blocker = lambda now: None
    agent._lane_flags = ModelLaneFlags()
    return agent


def _restore_jobs(tmp_path: Path) -> list[Any]:
    jobs = [
        JobStore(tmp_path / "jobs").load(UUID(p.stem))
        for p in (tmp_path / "jobs").glob("*.json")
    ]
    return [j for j in jobs if j.command["requested_by"] == IDLE_RESTORE_REQUESTER]


def test_restore_with_origin_dev_ahead_starts_the_last_ran_image_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, {MAIN: RAN})

    agent._maybe_idle_converge()

    (job,) = _restore_jobs(tmp_path)
    assert job.command["pinned_images"] == {MAIN: RAN}
    fake = agent.__dict__["executor"]
    assert fake.names().count("restore_pinned_images") == 1
    for forbidden in ("git_pull", "rebuild_scope", "compose_gen", "seed_infisical"):
        assert forbidden not in fake.names()
    assert ("restore_pinned_images", {MAIN: RAN}) in fake.calls


def test_restore_with_no_readable_last_ran_image_is_not_a_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, {})

    agent._maybe_idle_converge()

    assert _restore_jobs(tmp_path) == []
    assert agent.__dict__["executor"].calls == []


def test_last_ran_images_are_read_from_the_lane_containers() -> None:
    images = _handler().read_last_ran_images(MAIN_ONLY, run=_docker({MAIN: RAN}))
    assert images == {MAIN: RAN}
    assert _handler().read_last_ran_images(MAIN_ONLY, run=_docker({})) == {}
    # An id that is not a full sha256 image id is not a digest to start.
    assert (
        _handler().read_last_ran_images(MAIN_ONLY, run=_docker({MAIN: "latest"})) == {}
    )


def test_restore_command_carries_the_images_and_needs_no_ref() -> None:
    cmd = restore_command().model_copy(update={"pinned_images": {MAIN: RAN}})
    assert cmd.requested_by == IDLE_RESTORE_REQUESTER
    assert cmd.pinned_images == {MAIN: RAN}
    assert restore_command().pinned_images == {}
    assert EnumRuntimePresence.DOWN.restorable


def test_the_restore_tags_each_image_then_composes_without_build_or_pull() -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        calls.append(cmd)
        out = "omnibase-infra-omninode-runtime:latest" if "--format" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, out, "")

    ups: list[tuple[Any, ...]] = []

    def compose_up(*args: Any, **kwargs: Any) -> None:
        ups.append((args, kwargs))

    started = _handler().restore_pinned_images(
        _cmd(), compose_up, ("runtime", "scope"), print, run=run
    )

    assert started == [MAIN]
    ((args, kwargs),) = ups
    assert args[:3] == ("runtime", "scope", [MAIN]) and kwargs["build"] is False
    assert kwargs["compose_may_build"] is False
    assert ["docker", "image", "inspect", RAN] in calls
    assert ["docker", "tag", RAN, "omnibase-infra-omninode-runtime:latest"] in calls
    assert all(
        c[:2] in (["docker", "image"], ["docker", "inspect"], ["docker", "tag"])
        for c in calls
    )


def test_a_missing_image_fails_before_any_tag_or_recreate() -> None:
    calls: list[list[str]] = []

    def run(cmd: list[str], timeout: int, **_kw: object) -> Any:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "No such image")

    ups: list[object] = []

    with pytest.raises(RuntimeError, match="is not present"):
        _handler().restore_pinned_images(
            _cmd(), ups.append, ("runtime", "scope"), print, run=run
        )

    assert ups == [] and not any(c[:2] == ["docker", "tag"] for c in calls)

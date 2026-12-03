# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A build whose BuildKit daemon died is retried once on a fresh builder (OMN-25942).

MEASURED on h201, 2026-11-30: dev deploy job ``dd5e4e19`` ended 15:01:51Z with
``runtime_image_build_errored`` and the text ``failed to receive status: rpc
error: code = Unavailable desc = error reading from server: EOF``. The declared
lane builder container (``buildx_buildkit_onex-lane-buildkit-mem12g0``,
BuildKit v0.34.1) had panicked with a nil pointer dereference in
``bboltcachestorage.(*Store).AddLink`` and docker restarted it at 15:01:44Z
(``RestartCount=1``, ``OOMKilled=false``). The failure was the builder dying,
not the build being broken, yet the agent said "retrying it unchanged buys
nothing" and kept dev on the 14:00Z image.

Controls: a real build error (a failing RUN step) still fails at once on one
attempt, and a builder that is lost on both attempts still fails.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane, Phase, PhaseStatus, Scope
from deploy_agent.executor import DeployExecutor

# Verbatim from the recorded job record dd5e4e19 (15:01:51Z, h201).
RECORDED_BUILDER_LOST_STDERR = (
    "target runtime-worker: failed to receive status: rpc error: "
    "code = Unavailable desc = error reading from server: EOF"
)
RECORDED_STEP_FAILURE_STDERR = (
    'failed to solve: process "/bin/sh -c uv sync" did not complete '
    "successfully: exit code: 1"
)


def _is_compose_build(cmd: list[str]) -> bool:
    return "build" in cmd and "compose" in cmd


def _noop_phase_update(phase: Phase, status: PhaseStatus) -> None:
    return None


@pytest.fixture
def _no_workspace_staging(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        DeployExecutor, "_stage_workspace", staticmethod(lambda *a, **k: None)
    )
    monkeypatch.setattr(
        DeployExecutor, "_resolve_plugin_ref", lambda self, path, fallback="": "0" * 40
    )
    monkeypatch.setenv("OMNI_HOME", str(tmp_path))


def _drive(
    monkeypatch: pytest.MonkeyPatch, build_stderrs: list[tuple[int, str]]
) -> tuple[list[list[str]], list[int]]:
    """Run ``_compose_build`` with scripted build results; return builds, ensures."""
    builds: list[list[str]] = []
    ensures: list[int] = []
    scripted = iter(build_stderrs)

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        if _is_compose_build(cmd):
            builds.append(cmd)
            code, err = next(scripted)
            return subprocess.CompletedProcess(cmd, code, "", err)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    def _fake_builder_env(environ: Any, **kwargs: Any) -> dict[str, str]:
        ensures.append(1)
        return {}

    monkeypatch.setattr(executor_mod, "_run", _fake_run)
    monkeypatch.setattr(executor_mod, "lane_builder_env", _fake_builder_env)
    DeployExecutor()._compose_build(
        Scope.RUNTIME,
        "0" * 40,
        _noop_phase_update,
        build_source="workspace",
        runtime_lane=EnumRuntimeLane.DEV,
        git_ref="origin/dev",
    )
    return builds, ensures


@pytest.mark.unit
@pytest.mark.usefixtures("_no_workspace_staging")
class TestBuilderLostRetry:
    def test_builder_lost_then_healthy_builds_twice_and_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builds, ensures = _drive(
            monkeypatch, [(1, RECORDED_BUILDER_LOST_STDERR), (0, "")]
        )
        assert len(builds) == 2
        # The declared builder is ensured again before the retry, not reused blind.
        assert len(ensures) == 2

    def test_real_step_failure_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(RuntimeError, match="runtime_image_build_errored"):
            _drive(monkeypatch, [(1, RECORDED_STEP_FAILURE_STDERR), (0, "")])

    def test_builder_lost_twice_still_fails_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(RuntimeError, match="runtime_image_build_errored"):
            _drive(
                monkeypatch,
                [(1, RECORDED_BUILDER_LOST_STDERR), (1, RECORDED_BUILDER_LOST_STDERR)],
            )

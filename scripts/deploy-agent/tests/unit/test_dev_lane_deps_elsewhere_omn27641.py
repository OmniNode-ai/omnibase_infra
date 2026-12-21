# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27641 -- a lane whose bus and database run elsewhere starts neither.

The dev lane's bus and Postgres moved to lab Kubernetes. A lane manifest that lists
them in ``disabled_services`` must stop the agent's dependency convergence from
starting the retired Docker broker and an empty database, at startup, in the CORE
phase of a rebuild and in its observation, so the merge build can still run.
"""

from __future__ import annotations

import subprocess
from typing import Any

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import (
    SCOPE_SERVICES,
    EnumRuntimeLane,
    Phase,
    PhaseStatus,
    Scope,
)
from deploy_agent.executor import DeployExecutor

pytestmark = pytest.mark.unit

DEPS = frozenset(SCOPE_SERVICES[Scope.CORE])


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Declare the deps elsewhere and record every command that reaches the host."""
    real = executor_mod.lane_config_for
    seen: list[list[str]] = []

    def _lane(lane: EnumRuntimeLane) -> Any:
        return real(lane).model_copy(update={"disabled_services": DEPS})

    def _run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        seen.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _spawn(cmd: list[str], **kwargs: Any) -> Any:
        seen.append(list(cmd))
        raise AssertionError(f"compose spawned for a lane with no deps: {cmd}")

    def _verify(
        expected: list[str], *args: Any, **kwargs: Any
    ) -> tuple[bool, list[str]]:
        # The real poll waits out its 120 s deadline on an empty compose state.
        seen.append(["verify_containers_up", *expected])
        return False, list(expected)

    def _states(lane: EnumRuntimeLane = EnumRuntimeLane.DEV) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(executor_mod, "lane_config_for", _lane)
    monkeypatch.setattr(executor_mod, "_run", _run)
    monkeypatch.setattr(executor_mod, "_spawn_compose", _spawn)
    monkeypatch.setattr(executor_mod, "_compose_service_states", _states)
    monkeypatch.setattr(executor_mod, "verify_containers_up", _verify)
    monkeypatch.setattr(executor_mod, "_compose_env", lambda *a, **k: {})
    return seen


def test_convergence_starts_no_dep_the_lane_runs_elsewhere_omn27641(
    commands: list[list[str]],
) -> None:
    converged, was_down = DeployExecutor().converge_deps(lane=EnumRuntimeLane.DEV)

    assert (converged, was_down) == (True, [])
    assert commands == []


def test_the_core_phase_starts_no_dep_the_lane_runs_elsewhere_omn27641(
    commands: list[list[str]],
) -> None:
    executor = DeployExecutor()
    executor.reset_deploy_observations()
    phases: list[tuple[Phase, PhaseStatus]] = []

    executor._compose_up(
        Phase.CORE,
        Scope.CORE,
        [],
        lambda phase, status: phases.append((phase, status)),
        lane=EnumRuntimeLane.DEV,
        force_recreate=False,
    )

    assert commands == []
    assert phases[-1] == (Phase.CORE, PhaseStatus.SUCCESS)


def test_observation_names_no_dep_the_lane_runs_elsewhere_omn27641(
    commands: list[list[str]],
) -> None:
    assert DeployExecutor().observe_deps_convergence(EnumRuntimeLane.DEV) == []
    assert commands == []

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27238 AC1: a dev merge rebuilds the integration lane, from the agent's own idle tick.

The CI merge trigger names the integration lane for a merge to dev, but a GitHub-hosted
runner cannot reach the lab broker, so no CI command reaches the lab. The agent's idle
converge is the path that sees the merges there. On a lab dev agent that holds the
integration lane (``DEPLOY_AGENT_INTEGRATION_LANE=1``) the dev lane is pinned, so the
converge a lagging dev head asks for runs on the integration lane, judged against the
revision the integration lane runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from deploy_agent.events import EnumRuntimeLane

from .test_own_repo_lag_bound_omn26316 import (
    HEAD,
    RUNNING,
    _jobs,
    _own_repository_agent,
    _reading,
)

pytestmark = pytest.mark.unit

PINNED = frozenset({EnumRuntimeLane.DEV, EnumRuntimeLane.STABILITY_TEST})


def _pinned_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, integration_runs: str
) -> object:
    agent = _own_repository_agent(
        tmp_path,
        monkeypatch,
        max_lag_minutes=20,
        runtime_unchanged=False,
        reads=[],
    )
    agent._allowed_lanes = PINNED
    integration_reads: list[str] = []

    def integration(repository: str) -> str:
        integration_reads.append(repository)
        return HEAD if repository == "omnimarket" else integration_runs

    monkeypatch.setattr(_reading(), "integration_running_ref", integration)
    agent.integration_reads = integration_reads
    return agent


def test_a_lagging_dev_head_rebuilds_the_integration_lane_of_a_pinned_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _pinned_agent(tmp_path, monkeypatch, integration_runs=RUNNING)

    agent._maybe_idle_converge()

    jobs = _jobs(tmp_path)
    assert [job.command["runtime_lane"] for job in jobs] == [
        EnumRuntimeLane.STABILITY_TEST.value
    ]
    assert "omnibase_infra" in agent.integration_reads


def test_an_integration_lane_on_the_dev_head_is_not_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _pinned_agent(tmp_path, monkeypatch, integration_runs=HEAD)

    agent._maybe_idle_converge()

    assert _jobs(tmp_path) == []


def test_an_agent_that_is_not_pinned_still_converges_its_dev_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _own_repository_agent(
        tmp_path,
        monkeypatch,
        max_lag_minutes=20,
        runtime_unchanged=False,
        reads=[],
    )
    agent._allowed_lanes = frozenset({EnumRuntimeLane.DEV})

    agent._maybe_idle_converge()

    assert [job.command["runtime_lane"] for job in _jobs(tmp_path)] == [
        EnumRuntimeLane.DEV.value
    ]

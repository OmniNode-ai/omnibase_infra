# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27238 AC1: no merge rebuilds the dev lane, from CI or from the agent itself.

OMN-27238 moved the CI trigger so a merge to dev rebuilds the integration lane. The
2026-12-11 dev job records still showed the dev lane rebuilt from new merges, requested
by the agent's own idle tick: ``agent/overdue-dev-merge-build`` (the overdue check of
``node_deploy_job_reading_effect``) and ``agent/idle-converge-released`` (the idle
converge on a lagging dev head). On a lab dev agent that holds the integration lane
(``DEPLOY_AGENT_INTEGRATION_LANE=1``) the dev lane is pinned, so neither follows a merge.
The restore of a lane that is down stays: it runs the images the lane last ran.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.lane_policy import ENV_ALLOWED_LANES, ENV_INTEGRATION_LANE

from .test_own_repo_lag_bound_omn26316 import (
    _jobs,
    _own_repository_agent,
    _reading,
)

pytestmark = pytest.mark.unit


def test_a_lagging_dev_head_does_not_converge_a_pinned_dev_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _own_repository_agent(
        tmp_path,
        monkeypatch,
        max_lag_minutes=20,
        runtime_unchanged=False,
        reads=[],
    )
    agent._allowed_lanes = frozenset(
        {EnumRuntimeLane.DEV, EnumRuntimeLane.STABILITY_TEST}
    )

    agent._maybe_idle_converge()

    assert [
        job for job in _jobs(tmp_path) if job.command["runtime_lane"] == "dev"
    ] == []


def test_a_lagging_dev_head_still_converges_a_lane_that_is_not_pinned(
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

    assert len(_jobs(tmp_path)) == 1


def test_the_overdue_merge_check_requests_no_dev_build_on_a_pinned_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ALLOWED_LANES, "dev")
    monkeypatch.setenv(ENV_INTEGRATION_LANE, "1")
    reading = _reading()
    read: list[str] = []

    def settings() -> Any:
        read.append("settings")
        raise AssertionError("a pinned lane reads no overdue merge settings")

    monkeypatch.setattr(reading, "_idle_settings", settings)

    assert reading.check_overdue_dev_merges(force=True) is None
    assert read == []


def test_the_overdue_merge_check_still_runs_on_a_lane_that_is_not_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ALLOWED_LANES, "dev")
    monkeypatch.delenv(ENV_INTEGRATION_LANE, raising=False)
    reading = _reading()
    read: list[str] = []

    def settings() -> Any:
        read.append("settings")
        raise RuntimeError("settings read")

    monkeypatch.setattr(reading, "_idle_settings", settings)

    reading.check_overdue_dev_merges(force=True)

    assert read == ["settings"]


def test_a_failed_dev_job_does_not_rebuild_a_pinned_dev_lane_at_a_newer_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from .test_post_failure_converge_omn26429 import _agent as _failed_job_agent
    from .test_post_failure_converge_omn26429 import _post_failure_jobs, _tick

    agent = _failed_job_agent(tmp_path, monkeypatch)
    agent._allowed_lanes = frozenset(
        {EnumRuntimeLane.DEV, EnumRuntimeLane.STABILITY_TEST}
    )

    _tick(agent)

    assert _post_failure_jobs(tmp_path) == []


def test_a_failed_dev_job_still_rebuilds_a_lane_that_is_not_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from .test_post_failure_converge_omn26429 import _agent as _failed_job_agent
    from .test_post_failure_converge_omn26429 import _post_failure_jobs, _tick

    agent = _failed_job_agent(tmp_path, monkeypatch)
    agent._allowed_lanes = frozenset({EnumRuntimeLane.DEV})

    _tick(agent)

    assert len(_post_failure_jobs(tmp_path)) == 1

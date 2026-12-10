# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The stability follow does not spend the dev runtime's recreate window (OMN-19998).

On 2026-11-30 the 20:00Z window was spent by ``agent/stability-follow-tag`` at 20:00:21Z:
the follow asked the dev recreate window through ``_idle_converge_gate_open``, the window
recorded a recreate, and the follow then rebuilt only the stability lane (and failed on its
operator env). The dev merge build of b2ee7ddc8bf4 asked at 20:03:39Z and read
``window_spent``, so it waited for 21:00Z. The follow recreates the stability runtime, never
the dev runtime, so it asks the load gate and nothing else.

Run with ``-k stability_follow_dev_window``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.idle_converge import (
    STABILITY_FOLLOW_REQUESTER,
    EnumStabilityFollowVerdict,
    ModelStabilityFollowDecision,
)
from deploy_agent.routing import ModelLaneFlags

from omnibase_infra.handlers.dev_recreate_window.handler_dev_recreate_window import (
    DevRecreateWindowGate,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.nodes.node_dev_roll_events_effect.runtime_dev_roll_events import (
    window_admits,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY_ENV = REPO_ROOT / "docker" / "runtime-policy.env"
MERGE_BUILD_REQUESTER = "agent/overdue-dev-merge-build"
WINDOW_OPENS = datetime(2026, 11, 30, 20, 0, 21, tzinfo=UTC)
MERGE_BUILD_ASKS = datetime(2026, 11, 30, 20, 0, 40, tzinfo=UTC)


def _declared_policy() -> ModelDevRecreatePolicy:
    env: dict[str, str] = {}
    for line in POLICY_ENV.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.startswith("#"):
            env[key] = value
    return ModelDevRecreatePolicy.from_env(env)


def _agent(tmp_path: Path, clock: list[datetime], executed: list[object]) -> object:
    agent = agent_mod.DeployAgent.__new__(agent_mod.DeployAgent)
    agent.__dict__.update(
        _allowed_lanes=frozenset({EnumRuntimeLane.DEV, EnumRuntimeLane.STABILITY_TEST}),
        _lane_flags=ModelLaneFlags(),
        _load_gate=None,
        _load_gate_last_verdict=None,
        _stability_follow_attempted=set(),
        _stability_follow_last_verdict=None,
        _recreate_gate=DevRecreateWindowGate(
            _declared_policy(), lambda announcement: True, clock=lambda: clock[0]
        ),
        job_store=SimpleNamespace(
            state_dir=tmp_path,
            latest_terminal_status=lambda lane: None,
            has_active_job=lambda: False,
            accept=lambda correlation_id, payload: None,
        ),
        _idle_read_dev_tags=lambda repository: [],
        _idle_read_running_ref=lambda repository: None,
        _idle_running_contains=lambda *args: False,
        _stability_read_running_ref=lambda repository: None,
        _contains_newest=lambda *args: False,
        _execute_command=executed.append,
    )
    return agent


def test_stability_follow_dev_window_stays_open_for_the_dev_merge_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    follow = SimpleNamespace(
        correlation_id=uuid4(),
        requested_by=STABILITY_FOLLOW_REQUESTER,
        model_dump=lambda mode: {},
    )
    monkeypatch.setattr(agent_mod, "stability_follow_command", lambda *a: follow)
    monkeypatch.setattr(
        agent_mod,
        "decide_stability_follow",
        lambda inputs: ModelStabilityFollowDecision(
            verdict=EnumStabilityFollowVerdict.FOLLOW,
            followed_tag="dev-20261130200000-b2ee7ddc8bf4",
            followed_tag_sha="b2ee7ddc8bf4",
            detail="dev ran the tag and the stability lane runs another",
        ),
    )
    monkeypatch.setattr(agent_mod, "DEV_TAG_FOLLOWED_REPOSITORIES", ("omnimarket",))
    clock = [WINDOW_OPENS]
    executed: list[object] = []
    agent = _agent(tmp_path, clock, executed)

    agent._maybe_stability_follow(WINDOW_OPENS)

    assert executed == [follow], "the follow runs, so the gate admitted it"
    clock[0] = MERGE_BUILD_ASKS
    assert window_admits(agent, MERGE_BUILD_REQUESTER) is True, (
        "the stability follow spent the dev window; the dev merge build reads window_spent"
    )

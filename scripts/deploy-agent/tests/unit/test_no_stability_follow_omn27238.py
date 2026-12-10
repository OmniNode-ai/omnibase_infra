# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27238 AC4: no code path makes the stability lane follow the dev lane.

The integration lane is the stability runtime and the dev lane is lab
stable, pinned by digest. The OMN-19998 / OMN-21485 / OMN-24260 follow-dev rule
(``DEPLOY_AGENT_FOLLOW_STABILITY`` and the stability-follow tick) is removed, so
the deploy-agent unit, its policy and its idle tick carry none of it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from deploy_agent import agent, idle_converge, lane_policy
from deploy_agent.events import EnumRuntimeLane

AGENT_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("DEPLOY_AGENT_FOLLOW_STABILITY", "stability-follow-tag")


def _agent_unit_sources() -> list[Path]:
    roots = [AGENT_ROOT / "deploy", AGENT_ROOT / "deploy_agent"]
    return sorted(
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".service", ".env", ".template"}
    )


@pytest.mark.unit
def test_deploy_agent_unit_names_no_follow_stability_setting() -> None:
    offenders = [
        f"{path.relative_to(AGENT_ROOT)}: {token}"
        for path in _agent_unit_sources()
        for token in FORBIDDEN
        if token in path.read_text()
    ]
    assert offenders == []


@pytest.mark.unit
def test_no_follow_symbol_is_left_in_policy_or_idle_tick() -> None:
    assert not hasattr(lane_policy, "ENV_FOLLOW_STABILITY")
    assert not hasattr(lane_policy, "follows_stability")
    assert not hasattr(idle_converge, "decide_stability_follow")
    assert not hasattr(idle_converge, "stability_follow_command")
    assert not hasattr(agent.DeployAgent, "_maybe_stability_follow")


@pytest.mark.unit
def test_follow_env_no_longer_widens_a_dev_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEPLOY_AGENT_ALLOWED_LANES", "dev")
    monkeypatch.setenv("DEPLOY_AGENT_FOLLOW_STABILITY", "1")
    allowed = lane_policy.load_allowed_lanes_from_env()
    assert {lane.value for lane in allowed} == {"dev"}


@pytest.mark.parametrize(
    ("fence", "knob", "adds_integration"),
    [
        ("dev", "1", True),
        ("dev", "", False),
        ("prod", "1", False),
        ("dev,prod", "1", False),
    ],
)
def test_the_integration_setting_adds_its_lane_to_a_lab_dev_fence_only(
    monkeypatch: pytest.MonkeyPatch, fence: str, knob: str, adds_integration: bool
) -> None:
    monkeypatch.setenv("DEPLOY_AGENT_ALLOWED_LANES", fence)
    monkeypatch.setenv(lane_policy.ENV_INTEGRATION_LANE, knob)
    allowed = lane_policy.load_allowed_lanes_from_env()
    assert (EnumRuntimeLane.STABILITY_TEST in allowed) is adds_integration
    assert EnumRuntimeLane.PROD in allowed or "prod" not in fence

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""On the tracked dev agent unit's fence, the converge a dev merge asks for is an integration build (OMN-27238).

The fence is read from the tracked ``deploy-agent-dev.service`` through the agent's own
lane policy, and the command is the agent's own converge command, so the test fails when
either the unit or the agent stops sending dev merges to the integration lane.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.idle_converge import converge_command
from deploy_agent.lane_policy import (
    ENV_ALLOWED_LANES,
    ENV_INTEGRATION_LANE,
    load_allowed_lanes_from_env,
)

from omnibase_infra.nodes.node_deploy_job_reading_effect.runtime_failed_head_gate import (
    FailedHeadGate,
)

pytestmark = pytest.mark.integration

_UNIT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "deploy-agent"
    / "deploy"
    / "deploy-agent-dev.service"
)


def _gate(monkeypatch: pytest.MonkeyPatch) -> FailedHeadGate:
    environment = dict(
        re.findall(r"^Environment=(\w+)=(\S*)$", _UNIT.read_text(), re.MULTILINE)
    )
    for name in (ENV_ALLOWED_LANES, ENV_INTEGRATION_LANE, "DEPLOY_AGENT_TRACKING_REF"):
        monkeypatch.setenv(name, environment.get(name, ""))
    host = SimpleNamespace(_allowed_lanes=load_allowed_lanes_from_env())
    return FailedHeadGate(host, lambda refusal, now: None)


@pytest.mark.parametrize("released", [False, True])
def test_a_dev_merge_converge_is_an_integration_build_on_the_unit_fence(
    monkeypatch: pytest.MonkeyPatch, released: bool
) -> None:
    gate = _gate(monkeypatch)

    followed = gate.follow(converge_command(released=released))

    assert followed.model_dump(mode="json")["runtime_lane"] == (
        EnumRuntimeLane.STABILITY_TEST.value
    )


def test_a_dev_lane_converge_is_refused_on_the_unit_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _gate(monkeypatch).refuses(converge_command(released=True))

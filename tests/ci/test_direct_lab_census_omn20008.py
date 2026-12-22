# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Infra's receipt probe must receive the private census before measuring the lane."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit


@pytest.mark.live_contact("tests/ci/fixtures/omn20008_direct_census_recording.json")
@pytest.mark.parametrize("variant", ["configured", "unconfigured"])
def test_recorded_private_census_is_required_for_a_passing_receipt(
    recorded_response, variant
) -> None:
    from scripts.ci import lab_pass_receipt as lab

    reading = recorded_response[variant]
    responses = iter(reading["responses"])

    def replay(argv, *, timeout, env=None):
        response = next(responses)
        return subprocess.CompletedProcess(
            list(argv), response["returncode"], response["stdout"], response["stderr"]
        )

    check = lab.check_lane_sync(runner=replay)
    assert check.to_dict() == reading["check"]
    captured = datetime.fromisoformat(recorded_response["_provenance"]["captured_utc"])
    receipt = lab.build_receipt(
        sha=recorded_response["_provenance"]["base_sha"],
        lane=lab.EnumLabLane.COMPOSE_DEV,
        started_at=captured,
        finished_at=captured,
        checks=[check],
        agent_command_id=None,
    )
    if variant == "configured":
        assert check.ok and not check.indeterminate
        assert json.loads(check.evidence)["lanes_checked"]
        assert receipt.result.value == "PASS"
    else:
        assert not check.ok and check.indeterminate
        assert "ONEX_WORKSPACE_CONFIG_ROOT" in check.evidence
        assert receipt.result.value != "PASS"

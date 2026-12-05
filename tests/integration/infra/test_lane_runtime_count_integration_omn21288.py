# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The census runtime-count check reads the recorded dev lane through the real policy (OMN-21288).

Joins the committed policy file, the recorded live dev-lane inspection and the census
handler, without Docker or a running lane.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_lane_entry_point_census import (
    HandlerLaneEntryPointCensus,
    load_policy,
)
from omnibase_infra.models.lane_entry_point_census import (
    ModelLaneEntryPointCensusRequest,
)

REPO = Path(__file__).parents[3]
POLICY_PATH = REPO / "deploy" / "lane-census" / "runtime-entry-points.yaml"
RECORDED_PATH = (
    REPO
    / "tests/unit/nodes/node_lane_entry_point_census_effect/fixtures"
    / "dev_lane_census_recorded.json"
)


@pytest.mark.integration
@pytest.mark.live_contact(
    "tests/unit/nodes/node_lane_entry_point_census_effect/fixtures/dev_lane_census_recorded.json"
)
def test_standing_check_refuses_the_recorded_split_dev_lane() -> None:
    recorded = json.loads(RECORDED_PATH.read_text(encoding="utf-8"))
    request = ModelLaneEntryPointCensusRequest(
        policy=load_policy(POLICY_PATH),
        inspection=tuple(recorded["inspection"]),
        fail_on_shape_difference=True,
    )
    result = HandlerLaneEntryPointCensus().handle(request)
    assert result.success is False
    assert result.shape_matches is False
    assert "runs 17 runtime containers; the declared shape is 1" in result.error_message

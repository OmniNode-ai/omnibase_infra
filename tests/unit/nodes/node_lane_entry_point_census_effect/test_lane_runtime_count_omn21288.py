# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One-runtime plan T23: the census counts each lane's runtime containers against the declared one.

The declared count is data (``expected_runtime_containers`` in
``deploy/lane-census/runtime-entry-points.yaml``). A lane whose count differs is named in
``shape_differences`` and the run reads ``shape_matches=False``; nothing here starts or stops a
container.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from omnibase_infra.handlers.handler_lane_entry_point_census import (
    HandlerLaneEntryPointCensus,
    load_policy,
)
from omnibase_infra.models.lane_entry_point_census import (
    ModelLaneEntryPointCensusRequest,
    ModelLaneEntryPointCensusResult,
)

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).parent / "fixtures"
POLICY_PATH = (
    Path(__file__).parents[4] / "deploy" / "lane-census" / "runtime-entry-points.yaml"
)
PLANTED = json.loads((FIXTURES / "inspect_planted.json").read_text(encoding="utf-8"))
RECORDED_PATH = FIXTURES / "dev_lane_census_recorded.json"


@pytest.fixture
def recorded_response() -> dict[str, object]:
    recording: dict[str, object] = json.loads(RECORDED_PATH.read_text(encoding="utf-8"))
    return recording


def _named(*names: str) -> list[dict[str, object]]:
    return [item for item in PLANTED if str(item["Name"]) in names]


def _run(
    inspection: list[dict[str, object]],
    *,
    policy_overrides: dict[str, object] | None = None,
    fail_on_shape_difference: bool = False,
) -> ModelLaneEntryPointCensusResult:
    policy = load_policy(POLICY_PATH)
    if policy_overrides:
        policy = policy.model_copy(update=policy_overrides)
    request = ModelLaneEntryPointCensusRequest(
        policy=policy,
        inspection=tuple(copy.deepcopy(inspection)),
        fail_on_shape_difference=fail_on_shape_difference,
    )
    return HandlerLaneEntryPointCensus().handle(request)


def test_the_policy_declares_one_runtime_per_lane() -> None:
    assert load_policy(POLICY_PATH).expected_runtime_containers == 1


def test_a_lane_with_one_runtime_matches() -> None:
    result = _run(_named("/proj-a-runtime", "/proj-a-postgres"))
    assert result.success, result.error_message
    assert result.shape_matches is True
    assert result.shape_differences == ()
    (lane,) = result.censuses
    assert (lane.runtime_count, lane.expected_runtime_count) == (1, 1)


def test_a_split_lane_names_each_difference() -> None:
    result = _run(PLANTED)
    assert result.success, result.error_message
    assert result.shape_matches is False
    lane_a = next(c for c in result.censuses if c.lane == "proj-a")
    assert (lane_a.runtime_count, lane_a.expected_runtime_count) == (6, 1)
    assert result.shape_differences == (
        "lane proj-a runs 6 runtime containers; the declared shape is 1",
    )


def test_the_kept_outside_forwarder_is_not_a_second_runtime() -> None:
    result = _run(_named("/proj-b-runtime", "/proj-b-gateway-forwarder"))
    (lane,) = result.censuses
    assert lane.container_count == 2
    assert lane.runtime_count == 1
    assert result.shape_matches is True


@pytest.mark.live_contact(
    "tests/unit/nodes/node_lane_entry_point_census_effect/fixtures/dev_lane_census_recorded.json"
)
def test_the_recorded_dev_lane_reads_seventeen_against_one(
    recorded_response: dict[str, object],
) -> None:
    inspection = TypeAdapter(list[dict[str, object]]).validate_python(
        recorded_response["inspection"]
    )
    result = _run(inspection)
    assert result.shape_matches is False
    (lane,) = result.censuses
    assert (lane.runtime_count, lane.expected_runtime_count) == (17, 1)


def test_the_declared_count_is_data_not_code() -> None:
    result = _run(
        _named("/proj-a-runtime", "/proj-a-runtime-effects"),
        policy_overrides={"expected_runtime_containers": 2},
    )
    assert result.shape_matches is True
    assert (
        _run(_named("/proj-a-runtime", "/proj-a-runtime-effects")).shape_matches
        is False
    )


def test_the_standing_check_fails_loud_on_a_difference_and_passes_a_match() -> None:
    bad = _run(PLANTED, fail_on_shape_difference=True)
    assert bad.success is False
    assert "lane proj-a runs 6 runtime containers" in bad.error_message
    good = _run(
        _named("/proj-a-runtime", "/proj-a-postgres"), fail_on_shape_difference=True
    )
    assert good.success is True and good.shape_matches is True


def test_a_lane_holding_only_the_kept_outside_service_is_not_graded() -> None:
    result = _run(_named("/proj-b-gateway-forwarder"), fail_on_shape_difference=True)
    (lane,) = result.censuses
    assert (lane.container_count, lane.runtime_count) == (1, 0)
    assert result.success is True and result.shape_matches is True

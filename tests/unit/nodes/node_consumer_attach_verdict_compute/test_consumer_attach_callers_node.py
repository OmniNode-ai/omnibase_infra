# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the two callers ask of the node on top of its AC1 answers (OMN-28648 AC2)."""

from __future__ import annotations

from typing import Any

import pytest

from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)

pytestmark = pytest.mark.unit


def _group(name: str, topic: str, **extra: Any) -> dict[str, Any]:
    return {
        "contract": name,
        "topic": topic,
        "base_group": f"base-{name}",
        "effective_group": f"base-{name}.__t.{topic}",
        **extra,
    }


def _listed(groups: Any, state: str = "STABLE") -> tuple[dict[str, str], ...]:
    return tuple({"group": g["effective_group"], "state": state} for g in groups)


def _dim(name: str, status: str = "HEALTHY") -> ModelRuntimeHealthDimension:
    return ModelRuntimeHealthDimension(name=name, status=status, detail=name)


def _grade(**fields: Any) -> Any:
    request = ModelConsumerAttachVerdictComputeRequest.model_validate(fields)
    return HandlerConsumerAttachVerdictCompute().handle(request).grade_consumer_attach


def _given(before: str = "HEALTHY", middle: str = "HEALTHY", after: str = "HEALTHY"):
    return {
        "dimensions_before_coverage": (_dim("x_before", before),),
        "dimensions_after_attachment": (
            _dim("x_middle_1", middle),
            _dim("x_middle_2"),
        ),
        "dimensions_after_deadline": (_dim("x_after_1"), _dim("x_after_2", after)),
    }


def test_the_protocol_is_one_synchronous_method() -> None:
    handler = HandlerConsumerAttachVerdictCompute()
    assert isinstance(handler, ProtocolConsumerAttachVerdict)
    assert not hasattr(handler, "grade")
    assert not hasattr(ProtocolConsumerAttachVerdict, "grade")


def test_ten_dimensions_stand_in_the_callers_order() -> None:
    group = _group("a", "t")
    verdict = _grade(
        expected_groups=(group,), broker_groups=_listed((group,)), **_given()
    )
    assert [d.name for d in verdict.dimensions] == [
        "x_before",
        "empty_consumer_groups",
        "topic_coverage",
        "projection_attachment",
        "x_middle_1",
        "x_middle_2",
        "consumer_sync",
        "dispatch_deadline",
        "x_after_1",
        "x_after_2",
    ]


def test_nine_dimensions_stand_without_a_listing() -> None:
    verdict = _grade(broker_reading="not_available", **_given())
    assert [d.name for d in verdict.dimensions] == [
        "x_before",
        "consumer_coverage",
        "projection_attachment",
        "x_middle_1",
        "x_middle_2",
        "consumer_sync",
        "dispatch_deadline",
        "x_after_1",
        "x_after_2",
    ]


@pytest.mark.parametrize("where", ["before", "middle", "after"])
@pytest.mark.parametrize("status", ["DEGRADED", "CRITICAL"])
def test_the_grade_folds_the_given_dimensions(where: str, status: str) -> None:
    verdict = _grade(broker_reading="not_available", **_given(**{where: status}))
    assert verdict.grade.value == status


def test_the_counts_each_come_from_their_own_set() -> None:
    groups = tuple(_group(f"c{i}", f"t{i}") for i in range(6))
    listed = (
        *_listed(groups[:2]),
        *_listed(groups[2:3], "EMPTY"),
        {"group": "stranger-1", "state": "STABLE"},
        {"group": "stranger-2", "state": "EMPTY"},
        {"group": "", "state": "STABLE"},
    )
    verdict = _grade(expected_groups=groups, broker_groups=listed)
    assert verdict.consumer_group_count == 5
    assert verdict.empty_consumer_group_count == 1
    assert verdict.uncovered_topic_count == 4


@pytest.mark.parametrize("reading", ["not_available", "failed"])
def test_the_counts_are_zero_without_a_listing(reading: str) -> None:
    extra = (
        {"broker_failure": {"error_type": "E", "error_text": "t"}}
        if reading == "failed"
        else {}
    )
    verdict = _grade(
        broker_reading=reading, expected_groups=(_group("a", "t"),), **extra
    )
    assert verdict.consumer_group_count == 0
    assert verdict.empty_consumer_group_count == 0
    assert verdict.uncovered_topic_count == 0


def _projection(name: str, *topics: str) -> dict[str, Any]:
    return {"name": name, "subscribe_topics": topics}


def test_the_name_lists_are_whole_sorted_and_agree_with_the_dimension() -> None:
    lost = tuple(f"lost-{i:02d}" for i in range(12))
    sleeping = tuple(f"sleeping-{i:02d}" for i in range(10))
    projections = [_projection(n, "gone") for n in (*reversed(lost), *sleeping)]
    projections.append(_projection("attached", "t"))
    projections.append(_projection("idle", "quiet"))
    verdict = _grade(
        live_groups=(_group("a", "t"),),
        projections=tuple(projections),
        awaiting_first_request=sleeping,
        idle_topics=("quiet",),
    )
    assert verdict.unattached_projections == lost
    assert verdict.dormant_projections == sleeping
    detail = {d.name: d.detail for d in verdict.dimensions}["projection_attachment"]
    assert detail.startswith("12/23 declared projection(s)")
    assert "+4 more" in detail
    assert "10 dormant by lazy start" in detail


@pytest.mark.parametrize("reading", ["not_available", "failed"])
def test_no_live_registry_gives_no_name(reading: str) -> None:
    extra = (
        {"live_failure": {"error_type": "E", "error_text": "t"}}
        if reading == "failed"
        else {}
    )
    verdict = _grade(
        live_reading=reading, projections=(_projection("p", "gone"),), **extra
    )
    assert verdict.unattached_projections == ()
    assert verdict.dormant_projections == ()


@pytest.mark.parametrize("exemption", ["awaiting_first_request", "idle_topics"])
def test_an_unknown_contract_is_exempt_by_nothing(exemption: str) -> None:
    known = _group("a", "t")
    unknown = _group("b", "t", contract_known=False)
    value = ("a", "b") if exemption == "awaiting_first_request" else ("t",)
    verdict = _grade(live_groups=(known, unknown), **{exemption: value})
    assert verdict.uncovered_topic_count == 1
    detail = {d.name: d.detail for d in verdict.dimensions}["topic_coverage"]
    assert "base-b" in detail
    assert "base-a" not in detail


@pytest.mark.parametrize(
    ("count", "grade"), [(11, "DEGRADED"), (12, "CRITICAL")], ids=["eleven", "twelve"]
)
def test_one_waiting_contract_is_left_out_of_the_count(count: int, grade: str) -> None:
    groups = tuple(_group(f"c{i:02d}", f"t{i:02d}") for i in range(count))
    verdict = _grade(expected_groups=groups, awaiting_first_request=("c00",))
    assert verdict.uncovered_topic_count == count - 1
    assert {d.name: d.status for d in verdict.dimensions}["topic_coverage"] == grade


@pytest.mark.parametrize(
    ("state", "detail"),
    [
        ("EMPTY", "1/2 consumer groups are Empty"),
        ("STABLE", "All 2 consumer groups active"),
    ],
)
def test_the_listing_texts_stay_byte_for_byte(state: str, detail: str) -> None:
    groups = (_group("a", "t"), _group("b", "u"))
    verdict = _grade(
        expected_groups=groups,
        broker_groups=(*_listed(groups[:1]), *_listed(groups[1:], state)),
    )
    found = {d.name: d.detail for d in verdict.dimensions}
    assert found["empty_consumer_groups"] == detail


@pytest.mark.parametrize(
    ("fields", "detail"),
    [
        (
            {"broker_reading": "not_available"},
            "No bootstrap_servers configured — consumer checks skipped",
        ),
        (
            {"broker_reading": "not_available", "broker_client_missing": True},
            "confluent-kafka not installed — consumer checks skipped",
        ),
        (
            {
                "broker_reading": "failed",
                "broker_failure": {"error_type": "OSError", "error_text": "t"},
            },
            "Admin client error: OSError",
        ),
    ],
)
def test_the_no_listing_texts_stay_byte_for_byte(
    fields: dict[str, Any], detail: str
) -> None:
    found = {d.name: d.detail for d in _grade(**fields).dimensions}
    assert found["consumer_coverage"] == detail

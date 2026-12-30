# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The node behind the shared consumer attach checks and their planted faults (OMN-28648)."""

from __future__ import annotations

import re
from collections.abc import Callable

import pytest
from pydantic import ValidationError

from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from tests.helpers.consumer_attach_verdict_checks import (
    COMMAND_TOPIC,
    WINDOW_SECONDS,
    AttachGrading,
    ConsumerAttachVerdictChecks,
    ConsumerAttachVerdictDifferenceChecks,
    deadline,
    detail_of,
    grade_of,
    sync_group,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachGrade,
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    ModelMalformedEntry,
)
from tests.unit.runtime.health.test_consumer_attach_verdict_checks import (
    CHECK_NAMES,
    DIFFERENCE_FAULTS,
    DIFFERENCE_NAMES,
    PLANTED_FAULTS,
    POINT_FAULTS,
)

pytestmark = pytest.mark.unit

_UNSTATABLE = (
    "check_difference_a_malformed_deadline_reading_is_a_failed_read",
    "drops_malformed_entries",
)

_POINT_AND_PLANTED = [
    *POINT_FAULTS,
    *((check, fault, words) for check, (fault, words) in PLANTED_FAULTS.items()),
]


# The node's records name a word as a word; the shared records call it an id or name.
_NODE_NAMES = {
    "contract_name": "contract",
    "base_group_id": "base_group",
    "effective_group_id": "effective_group",
    "group_id": "group",
}


def _node_readings(request: ModelAttachGradingRequest) -> dict[str, object]:
    data = request.model_dump()
    for field in ("expected_groups", "live_groups", "broker_groups"):
        data[field] = tuple(
            {_NODE_NAMES.get(key, key): value for key, value in group.items()}
            for group in data[field]
        )
    return data


async def grade_with_node(
    request: ModelAttachGradingRequest,
) -> ModelAttachGradingVerdict:
    """The node's verdict of ``request``, in the records the shared checks speak."""
    node_request = ModelConsumerAttachVerdictComputeRequest.model_validate(
        _node_readings(request)
    )
    result = HandlerConsumerAttachVerdictCompute().handle(node_request)
    # The shared record speaks of the grade, the dimensions and the gate only.
    return ModelAttachGradingVerdict.model_validate(
        result.grade_consumer_attach.model_dump(include={"grade", "dimensions", "gate"})
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_node_passes_check(check_name: str) -> None:
    await getattr(ConsumerAttachVerdictChecks(grade_with_node), check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_node_passes_difference_check(check_name: str) -> None:
    await getattr(ConsumerAttachVerdictDifferenceChecks(grade_with_node), check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check_name", "fault", "words"),
    _POINT_AND_PLANTED,
    ids=[f"{c}-{f.__name__}" for c, f, _ in _POINT_AND_PLANTED],
)
async def test_planted_fault_over_the_node_is_refused(
    check_name: str, fault: Callable[[AttachGrading], AttachGrading], words: str
) -> None:
    wrong: AttachGrading = fault(grade_with_node)  # the fault wraps the node
    with pytest.raises(AssertionError, match=words):
        await getattr(ConsumerAttachVerdictChecks(wrong), check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check_name", "fault", "words"),
    DIFFERENCE_FAULTS,
    ids=[f"{c}-{f.__name__}" for c, f, _ in DIFFERENCE_FAULTS],
)
async def test_planted_fault_over_the_node_turns_a_difference_red(
    check_name: str, fault: Callable[[AttachGrading], AttachGrading], words: str
) -> None:
    wrong: AttachGrading = fault(grade_with_node)  # the fault wraps the node
    refusal: type[Exception] = AssertionError
    if (check_name, fault.__name__) == _UNSTATABLE:
        # Without its entry, an answered reading with no record is not a request the
        # node takes: its own records refuse it before anything is graded.
        refusal, words = ValidationError, "needs a malformed entry"
    with pytest.raises(refusal, match=words):
        await getattr(ConsumerAttachVerdictDifferenceChecks(wrong), check_name)()


@pytest.mark.asyncio
async def test_node_names_three_abandoned_dispatches_and_counts_the_rest() -> None:
    orphans = ("orphan-a", "orphan-b", "orphan-c", "orphan-d", "orphan-e")
    record = ModelDispatchDeadlineStatus(
        deadline_seconds=30.0,
        orphan_limit=10,
        orphaned_dispatches=len(orphans),
        degrading_orphans=0,
        deadline_expiries_total=len(orphans),
        oldest_orphan_age_seconds=40.0,
        orphans=orphans,
    )

    verdict = await grade_with_node(
        ModelAttachGradingRequest(
            deadline_reading=EnumAttachReading.ANSWERED, deadline_status=record
        )
    )

    detail = verdict.dimensions[-1].detail
    assert detail.endswith(": orphan-a; orphan-b; orphan-c; +2 more")


@pytest.mark.asyncio
async def test_node_puts_sync_before_deadline() -> None:
    verdict = await grade_with_node(ModelAttachGradingRequest())

    assert [d.name for d in verdict.dimensions[-2:]] == [
        "consumer_sync",
        "dispatch_deadline",
    ]


@pytest.mark.asyncio
async def test_sync_detail_names_five_groups_per_list_in_reading_order() -> None:
    groups = tuple(
        sync_group(f"{prefix}-{i}", stalled_seconds=seconds)
        for i in range(6)
        for prefix, seconds in (("late", WINDOW_SECONDS), ("held", WINDOW_SECONDS / 2))
    )
    verdict = await grade_with_node(ModelAttachGradingRequest(sync_groups=groups))

    detail = detail_of(verdict, "consumer_sync")
    assert re.findall(r"(?:late|held)-[0-9]+", detail) == [
        f"{prefix}-{i}" for prefix in ("late", "held") for i in range(5)
    ]
    assert detail.count("+1 more") == 1


@pytest.mark.asyncio
async def test_malformed_deadline_entry_degrades_a_healthy_record() -> None:
    record = deadline(0)
    assert record.status == "healthy"
    entry = ModelMalformedEntry(
        source=EnumReadingSource.DEADLINE,
        index=1,
        identity="bad-entry",
        detail="invalid",
    )
    verdict = await grade_with_node(
        ModelAttachGradingRequest(
            deadline_reading=EnumAttachReading.ANSWERED,
            deadline_status=record,
            malformed=(entry,),
        )
    )

    assert grade_of(verdict, "dispatch_deadline") is EnumAttachGrade.DEGRADED
    assert "bad-entry" in detail_of(verdict, "dispatch_deadline")
    assert verdict.grade is EnumAttachGrade.DEGRADED


@pytest.mark.asyncio
async def test_omitted_handler_routing_requires_a_command_contract() -> None:
    # The shared adapter dumps defaults. Omit the field at the node boundary.
    request = ModelConsumerAttachVerdictComputeRequest.model_validate(
        {"contracts": ({"name": "worker", "subscribe_topics": (COMMAND_TOPIC,)},)}
    )
    result = HandlerConsumerAttachVerdictCompute().handle(request)
    verdict = result.grade_consumer_attach

    assert verdict.gate.required_contracts == ("worker",)
    assert verdict.gate.pending_contracts == ("worker",)
    assert not verdict.gate.ready

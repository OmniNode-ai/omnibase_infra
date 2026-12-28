# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The node behind the shared consumer attach checks and their planted faults (OMN-28648)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handler import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.models.model_consumer_attach_verdict_compute import (
    ModelConsumerAttachVerdictComputeRequest,
)
from tests.helpers.consumer_attach_verdict_checks import (
    AttachGrading,
    ConsumerAttachVerdictChecks,
    ConsumerAttachVerdictDifferenceChecks,
)
from tests.helpers.consumer_attach_verdict_records import (
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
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


async def grade_with_node(
    request: ModelAttachGradingRequest,
) -> ModelAttachGradingVerdict:
    """The node's verdict of ``request``, in the records the shared checks speak."""
    node_request = ModelConsumerAttachVerdictComputeRequest.model_validate(
        request.model_dump()
    )
    verdict = await HandlerConsumerAttachVerdictCompute().grade(node_request)
    return ModelAttachGradingVerdict.model_validate(verdict.model_dump())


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

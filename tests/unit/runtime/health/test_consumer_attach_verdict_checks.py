# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28647: the attach verdict checks, green on the old code, red on planted faults."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from tests.helpers.consumer_attach_verdict_checks import (
    COMMAND_TOPIC,
    AttachGrading,
    ConsumerAttachVerdictChecks,
    EnumAttachGrade,
    EnumAttachReading,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    attempt,
    covered,
    deadline,
    exclusion,
    facts,
    projection,
    sync_group,
)
from tests.helpers.consumer_attach_verdict_old_code import grade_with_old_code

pytestmark = pytest.mark.unit

CHECK_NAMES = tuple(
    sorted(n for n in vars(ConsumerAttachVerdictChecks) if n.startswith("check_"))
)


def ignores_a_group_that_is_not_ready(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a group that is not ready is ignored."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        filtered = request.model_copy(
            update={
                "sync_groups": tuple(
                    group for group in request.sync_groups if group.ready
                )
            }
        )
        return await grade(filtered)

    return faulty


def fails_a_stall_inside_its_window(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a stall inside its window is a fault."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if any(group.stalled for group in request.sync_groups):
            return verdict.model_copy(
                update={
                    "sync_grade": EnumAttachGrade.CRITICAL,
                    "grade": EnumAttachGrade.CRITICAL,
                }
            )
        return verdict

    return faulty


def forgives_a_stall_at_its_window(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a stall equal to its window is still ready."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        request = request.model_copy(
            update={
                "sync_groups": tuple(
                    group.model_copy(
                        update={"stalled_seconds": group.stalled_seconds - 1.0}
                    )
                    if group.stalled_seconds == group.unready_after_seconds
                    else group
                    for group in request.sync_groups
                )
            }
        )
        verdict = await grade(request)
        return verdict

    return faulty


def forgets_a_failed_rejoin(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed rejoin is forgotten."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        request = request.model_copy(
            update={
                "sync_groups": tuple(
                    group.model_copy(update={"last_rejoin_failed": False})
                    for group in request.sync_groups
                )
            }
        )
        return await grade(request)

    return faulty


def fails_a_transport_that_cannot_answer(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a transport that cannot answer is failed."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if request.sync_reading is EnumAttachReading.NOT_AVAILABLE:
            return verdict.model_copy(
                update={
                    "sync_grade": EnumAttachGrade.CRITICAL,
                    "grade": EnumAttachGrade.CRITICAL,
                }
            )
        return verdict

    return faulty


def grades_a_failed_sync_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed sync read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.sync_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={"sync_reading": EnumAttachReading.ANSWERED}
            )
        return await grade(request)

    return faulty


def grades_a_failed_deadline_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed deadline read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.deadline_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={"deadline_reading": EnumAttachReading.ANSWERED}
            )
        verdict = await grade(request)
        return verdict

    return faulty


def grades_a_failed_broker_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed broker read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.broker_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={"broker_reading": EnumAttachReading.NOT_AVAILABLE}
            )
        verdict = await grade(request)
        return verdict

    return faulty


def takes_the_best_grade_for_the_worst(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the best part grade is taken as the whole grade."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        parts = (
            verdict.sync_grade,
            verdict.deadline_grade,
            verdict.broker_grade,
            verdict.projection_grade,
        )
        if EnumAttachGrade.HEALTHY in parts:
            best = EnumAttachGrade.HEALTHY
        elif EnumAttachGrade.DEGRADED in parts:
            best = EnumAttachGrade.DEGRADED
        else:
            best = EnumAttachGrade.CRITICAL
        return verdict.model_copy(update={"grade": best})

    return faulty


def raises_the_orphan_limit_by_one(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the orphan limit is one higher than declared."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.deadline_status is not None:
            request = request.model_copy(
                update={
                    "deadline_status": request.deadline_status.model_copy(
                        update={
                            "orphan_limit": request.deadline_status.orphan_limit + 1
                        }
                    )
                }
            )
        verdict = await grade(request)
        return verdict.model_copy(update={})

    return faulty


def degrades_orphans_past_the_grace(grade: AttachGrading) -> AttachGrading:
    """Planted fault: an orphan past its grace still degrades."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.deadline_status is not None:
            request = request.model_copy(
                update={
                    "deadline_status": request.deadline_status.model_copy(
                        update={
                            "degrading_orphans": request.deadline_status.orphaned_dispatches
                        }
                    )
                }
            )
        verdict = await grade(request)
        return verdict

    return faulty


def reads_an_empty_group_as_stable(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a group the broker lists Empty is read as stable."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        modified = request.model_copy(
            update={
                "broker_groups": tuple(
                    group.model_copy(update={"state": "STABLE"})
                    for group in request.broker_groups
                )
            }
        )
        verdict = await grade(modified)
        return verdict.model_copy(update={})

    return faulty


def never_grades_coverage_critical(grade: AttachGrading) -> AttachGrading:
    """Planted fault: uncovered topics are never worse than DEGRADED."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if verdict.broker_grade is EnumAttachGrade.CRITICAL:
            return verdict.model_copy(update={"broker_grade": EnumAttachGrade.DEGRADED})
        return verdict

    return faulty


def counts_a_waiting_contract_as_missing(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a waiting contract is counted as missing."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(
            request.model_copy(
                update={
                    "idle_topics": (),
                    "awaiting_first_request": (),
                    "exclusions": (),
                }
            )
        )
        return verdict.model_copy(update={})

    return faulty


def excuses_every_projection(grade: AttachGrading) -> AttachGrading:
    """Planted fault: every projection is excused as waiting."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request.model_copy(update={"projections": ()}))
        return verdict

    return faulty


def requires_every_contract(grade: AttachGrading) -> AttachGrading:
    """Planted fault: every contract is required for readiness."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        request = request.model_copy(
            update={
                "contracts": tuple(
                    contract.model_copy(
                        update={
                            "subscribe_topics": (COMMAND_TOPIC,),
                            "plugin_managed": False,
                            "has_handler_routing": True,
                        }
                    )
                    for contract in request.contracts
                )
            }
        )
        verdict = await grade(request)
        return verdict.model_copy(update={})

    return faulty


def reads_no_result_as_attached(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a contract with no result is read as ready."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if verdict.gate.pending_contracts:
            return verdict.model_copy(
                update={
                    "gate": verdict.gate.model_copy(update={"ready": True}),
                }
            )
        return verdict

    return faulty


def keeps_the_first_attach_attempt(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the first attach attempt wins."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        request = request.model_copy(
            update={"attempts": tuple(reversed(request.attempts))}
        )
        verdict = await grade(request)
        return verdict

    return faulty


def lets_an_exclusion_hide_a_tried_contract(grade: AttachGrading) -> AttachGrading:
    """Planted fault: an exclusion hides a contract that was tried."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.exclusions:
            request = request.model_copy(update={"attempts": ()})
        verdict = await grade(request)
        return verdict

    return faulty


PLANTED_FAULTS = {
    "check_one_group_that_is_not_ready_is_critical": ignores_a_group_that_is_not_ready,
    "check_a_stall_inside_its_window_is_named_but_no_fault": fails_a_stall_inside_its_window,
    "check_the_window_is_an_exact_limit": forgives_a_stall_at_its_window,
    "check_a_failed_rejoin_is_a_fault_inside_the_window": forgets_a_failed_rejoin,
    "check_a_transport_that_cannot_answer_is_stated_and_not_failed": fails_a_transport_that_cannot_answer,
    "check_a_failed_sync_read_is_degraded": grades_a_failed_sync_read_healthy,
    "check_a_failed_deadline_read_is_degraded": grades_a_failed_deadline_read_healthy,
    "check_a_failed_broker_read_is_degraded": grades_a_failed_broker_read_healthy,
    "check_the_worst_grade_wins": takes_the_best_grade_for_the_worst,
    "check_the_orphan_limit_is_an_exact_limit": raises_the_orphan_limit_by_one,
    "check_orphans_past_the_grace_do_not_degrade": degrades_orphans_past_the_grace,
    "check_a_group_the_broker_holds_empty_is_not_healthy": reads_an_empty_group_as_stable,
    "check_more_than_ten_uncovered_topics_is_critical": never_grades_coverage_critical,
    "check_a_contract_waiting_for_its_first_record_is_never_missing": counts_a_waiting_contract_as_missing,
    "check_a_projection_that_is_not_waiting_is_missing": excuses_every_projection,
    "check_only_contracts_that_take_commands_are_required": requires_every_contract,
    "check_a_required_contract_with_no_result_blocks": reads_no_result_as_attached,
    "check_the_newest_attach_attempt_wins": keeps_the_first_attach_attempt,
    "check_an_exclusion_never_hides_a_tried_contract": lets_an_exclusion_hide_a_tried_contract,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_old_code_passes_check(check_name: str) -> None:
    """The old code passes each shared check (OMN-28647 AC1)."""
    checks = ConsumerAttachVerdictChecks(grade_with_old_code)
    await getattr(checks, check_name)()


def test_old_code_doubled_key_is_refused() -> None:
    """A doubled key is refused by the request record."""
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(sync_groups=(sync_group("a"), sync_group("a")))
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(
            projections=(projection("p", "t"), projection("p", "t"))
        )
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(contracts=(facts("a"), facts("a")))
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(
            exclusions=(exclusion("a", EnumContractAttachExclusionReason.NOT_WIRED),)
            * 2
        )
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(
            attempts=(
                attempt(
                    ("a", EnumContractAttachStatus.ATTACHED),
                    ("a", EnumContractAttachStatus.FAILED),
                ),
            )
        )
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(expected_groups=covered(1, "STABLE")[0] * 2)
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(broker_groups=covered(1, "STABLE")[1] * 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_planted_fault_turns_its_check_red(check_name: str) -> None:
    """Each check goes red on its planted fault (OMN-28647 AC2)."""
    faulty = PLANTED_FAULTS[check_name](grade_with_old_code)
    checks = ConsumerAttachVerdictChecks(faulty)
    with pytest.raises(AssertionError):
        await getattr(checks, check_name)()


def test_planted_fault_table_covers_every_check() -> None:
    """A check without a planted fault is refused (OMN-28647 AC2)."""
    assert sorted(PLANTED_FAULTS) == list(CHECK_NAMES)

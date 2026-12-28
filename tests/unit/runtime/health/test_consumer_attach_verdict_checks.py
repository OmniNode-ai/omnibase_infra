# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28647: the attach verdict checks, green on the old code, red on planted faults."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from enum import Enum, StrEnum
from pathlib import Path
from typing import get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.event_bus.model_topic_set_readiness import (
    ModelTopicSetReadiness,
)
from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
)
from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.enums.enum_contract_attach_gate_phase import (
    EnumContractAttachGatePhase,
)
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
)
from omnibase_infra.runtime.health.projection_liveness import MAX_NAMED_PROJECTIONS
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    _MAX_NAMED_ORPHANS,
    _MAX_NAMED_SYNC,
)
from tests.helpers import consumer_attach_verdict_records as records
from tests.helpers.consumer_attach_verdict_checks import (
    BROKER_DIMENSIONS,
    COMMAND_TOPIC,
    EVENT_TOPIC,
    AttachGrading,
    ConsumerAttachVerdictChecks,
    ConsumerAttachVerdictDifferenceChecks,
    attempt,
    broker_grade_of,
    covered,
    deadline,
    detail_of,
    dimension_named,
    exclusion,
    expected_group,
    facts,
    failure,
    find_dimension,
    listing,
    projection,
    sync_group,
)
from tests.helpers.consumer_attach_verdict_old_code import grade_with_old_code
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachGrade,
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    ModelMalformedEntry,
)
from tests.helpers.consumer_attach_verdict_reference import grade_with_reference

pytestmark = pytest.mark.unit

CHECK_NAMES = tuple(
    sorted(n for n in vars(ConsumerAttachVerdictChecks) if n.startswith("check_"))
)


DIFFERENCE_NAMES = tuple(
    sorted(
        n for n in vars(ConsumerAttachVerdictDifferenceChecks) if n.startswith("check_")
    )
)
SIGNATURES = (
    Path(__file__).parents[1] / "fixtures" / "consumer_attach_verdict_signatures.md"
)


def _with_dimension(
    verdict: ModelAttachGradingVerdict,
    name: str,
    *,
    status: str | None = None,
    detail: str | None = None,
) -> ModelAttachGradingVerdict:
    """``verdict`` with the dimension ``name`` rewritten."""
    changes: dict[str, str] = {}
    if status is not None:
        changes["status"] = status
    if detail is not None:
        changes["detail"] = detail
    return verdict.model_copy(
        update={
            "dimensions": tuple(
                d.model_copy(update=changes) if d.name == name else d
                for d in verdict.dimensions
            )
        }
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
            return _with_dimension(
                verdict, "consumer_sync", status="CRITICAL"
            ).model_copy(update={"grade": EnumAttachGrade.CRITICAL})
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
            return _with_dimension(
                verdict, "consumer_sync", status="CRITICAL"
            ).model_copy(update={"grade": EnumAttachGrade.CRITICAL})
        return verdict

    return faulty


def grades_a_failed_sync_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed sync read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.sync_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={
                    "sync_reading": EnumAttachReading.ANSWERED,
                    "sync_failure": None,
                }
            )
        return await grade(request)

    return faulty


def grades_a_failed_deadline_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed deadline read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.deadline_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={
                    "deadline_reading": EnumAttachReading.NOT_AVAILABLE,
                    "deadline_failure": None,
                }
            )
        verdict = await grade(request)
        return verdict

    return faulty


def grades_a_failed_broker_read_healthy(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed broker read is graded HEALTHY."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.broker_reading is EnumAttachReading.FAILED:
            request = request.model_copy(
                update={
                    "broker_reading": EnumAttachReading.NOT_AVAILABLE,
                    "broker_failure": None,
                }
            )
        verdict = await grade(request)
        return verdict

    return faulty


def takes_the_best_grade_for_the_worst(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the best part grade is taken as the whole grade."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        parts = tuple(EnumAttachGrade(d.status) for d in verdict.dimensions)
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
        if broker_grade_of(verdict) is EnumAttachGrade.CRITICAL:
            return _with_dimension(verdict, "topic_coverage", status="DEGRADED")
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


def puts_live_groups_in_place_of_expected(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the live groups stand where the expected ones belong."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(
            request.model_copy(update={"expected_groups": request.live_groups})
        )

    return faulty


def counts_the_expected_groups_over_the_live_ones(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: live groups are ignored and the expected ones covered."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(request.model_copy(update={"live_groups": ()}))

    return faulty


def compares_the_base_id_with_the_broker(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the broker listing is searched for the base group id."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        groups = (*request.expected_groups, *request.live_groups)
        effective = {g.effective_group_id for g in groups}
        base = {g.base_group_id: g.effective_group_id for g in groups}
        listed = tuple(
            b.model_copy(update={"group_id": base[b.group_id]})
            if b.group_id in base
            else b.model_copy(update={"group_id": f"other-{b.group_id}"})
            if b.group_id in effective
            else b
            for b in request.broker_groups
        )
        return await grade(request.model_copy(update={"broker_groups": listed}))

    return faulty


def names_the_base_id_for_the_effective_one(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a detail names the base id where the effective id belongs."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        for group in request.live_groups:
            found = find_dimension(verdict, "topic_coverage")
            if found is not None:
                verdict = _with_dimension(
                    verdict,
                    "topic_coverage",
                    detail=found.detail.replace(
                        group.effective_group_id, group.base_group_id
                    ),
                )
        return verdict

    return faulty


def writes_one_broker_grade_on_the_other(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the grade of one broker dimension is written on the other."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        empty = find_dimension(verdict, "empty_consumer_groups")
        topics = find_dimension(verdict, "topic_coverage")
        if empty is None or topics is None:
            return verdict
        swapped = _with_dimension(verdict, "topic_coverage", status=empty.status)
        return _with_dimension(swapped, "empty_consumer_groups", status=topics.status)

    return faulty


def folds_the_broker_dimensions_into_one(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the broker dimensions are folded into one."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        broker = [d for d in verdict.dimensions if d.name in BROKER_DIMENSIONS]
        folded = broker[-1].model_copy(
            update={"detail": "; ".join(d.detail for d in broker)}
        )
        others = tuple(d for d in verdict.dimensions if d.name not in BROKER_DIMENSIONS)
        return verdict.model_copy(update={"dimensions": (*others, folded)})

    return faulty


def reads_an_unknown_group_as_stable(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a group in state UNKNOWN is read as covering."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        listed = tuple(
            b.model_copy(update={"state": "STABLE"}) if b.state == "UNKNOWN" else b
            for b in request.broker_groups
        )
        return await grade(request.model_copy(update={"broker_groups": listed}))

    return faulty


def grades_ten_uncovered_as_critical(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the CRITICAL boundary is moved down by one."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        topics = find_dimension(verdict, "topic_coverage")
        if topics is not None and topics.detail.startswith("10 "):
            return _with_dimension(verdict, "topic_coverage", status="CRITICAL")
        return verdict

    return faulty


def gives_one_reason_for_an_unavailable_broker(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: a missing client is reported as a missing address."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(request.model_copy(update={"broker_client_missing": False}))

    return faulty


def replaces_the_failure_text(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the exception text is replaced by a fixed one."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        update = {
            name: failed.model_copy(update={"error_text": "read failed"})
            for name in ("sync_failure", "deadline_failure")
            if (failed := getattr(request, name)) is not None
        }
        return await grade(request.model_copy(update=update))

    return faulty


def replaces_the_failure_type(grade: AttachGrading) -> AttachGrading:
    """Planted fault: every broker failure is named RuntimeError."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        failed = request.broker_failure
        if failed is None:
            return await grade(request)
        renamed = failed.model_copy(update={"error_type": "RuntimeError"})
        return await grade(request.model_copy(update={"broker_failure": renamed}))

    return faulty


def reads_a_missing_sync_source_as_empty(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a source that is not there is read as answering nothing."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if request.sync_reading is EnumAttachReading.NOT_AVAILABLE:
            request = request.model_copy(
                update={"sync_reading": EnumAttachReading.ANSWERED}
            )
        return await grade(request)

    return faulty


def drops_the_orphan_names(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the abandoned dispatches are counted but not named."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        found = find_dimension(verdict, "dispatch_deadline")
        if found is None:
            return verdict
        return _with_dimension(
            verdict, "dispatch_deadline", detail=found.detail.split(": parked")[0]
        )

    return faulty


def forgives_a_failed_rejoin_with_no_stall(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed rejoin counts only beside a stall."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        groups = tuple(
            g.model_copy(update={"last_rejoin_failed": False})
            if g.stalled_seconds == 0
            else g
            for g in request.sync_groups
        )
        return await grade(request.model_copy(update={"sync_groups": groups}))

    return faulty


def lets_a_deferral_hide_a_failed_attempt(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a demand deferral hides an attempt that failed."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        deferred = {
            e.contract_name
            for e in request.exclusions
            if e.reason is EnumContractAttachExclusionReason.DEMAND_DEFERRED
        }
        attempts = tuple(
            a.model_copy(
                update={
                    "results": tuple(
                        r for r in a.results if r.contract_name not in deferred
                    )
                }
            )
            for a in request.attempts
        )
        return await grade(request.model_copy(update={"attempts": attempts}))

    return faulty


def puts_blocked_ahead_of_pending(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed contract blocks the gate while one is pending."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if not verdict.gate.failed_contracts:
            return verdict
        gate = verdict.gate.model_copy(
            update={"phase": EnumContractAttachGatePhase.BLOCKED}
        )
        return verdict.model_copy(update={"gate": gate})

    return faulty


def counts_only_the_interleave_exclusions(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the exclusions of the deferral are lost."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        kept = tuple(
            e
            for e in request.exclusions
            if e.reason is not EnumContractAttachExclusionReason.DEMAND_DEFERRED
        )
        return await grade(request.model_copy(update={"exclusions": kept}))

    return faulty


def lists_an_attached_deferred_contract_as_required(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: a deferred contract that attached stays in the required set."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        attached = {
            r.contract_name
            for a in request.attempts
            for r in a.results
            if r.status is EnumContractAttachStatus.ATTACHED
        }
        kept = tuple(e for e in request.exclusions if e.contract_name not in attached)
        return await grade(request.model_copy(update={"exclusions": kept}))

    return faulty


def opens_the_gate_before_any_result(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a gate with no result is attached."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        if not request.attempts:
            request = request.model_copy(update={"contracts": ()})
        return await grade(request)

    return faulty


def drops_malformed_entries(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a malformed entry is dropped silently."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(request.model_copy(update={"malformed": ()}))

    return faulty


def falls_back_silently_on_a_failed_live_read(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: a failed live read is read as an empty registry."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(
            request.model_copy(
                update={
                    "live_reading": EnumAttachReading.ANSWERED,
                    "live_failure": None,
                }
            )
        )

    return faulty


def excuses_every_expected_group(grade: AttachGrading) -> AttachGrading:
    """Planted fault: every expected group is excused as waiting."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        everyone = tuple(g.contract_name for g in request.expected_groups)
        return await grade(
            request.model_copy(update={"awaiting_first_request": everyone})
        )

    return faulty


def excuses_only_the_idle_topics(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a contract awaiting its first request is not excused."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(request.model_copy(update={"awaiting_first_request": ()}))

    return faulty


def adds_degraded_parts_into_critical(grade: AttachGrading) -> AttachGrading:
    """Planted fault: three DEGRADED parts are taken for a CRITICAL whole."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if [d.status for d in verdict.dimensions].count("DEGRADED") >= 3:
            return verdict.model_copy(update={"grade": EnumAttachGrade.CRITICAL})
        return verdict

    return faulty


def caps_the_whole_beside_a_bad_reading(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a malformed entry or failed live read writes DEGRADED on the whole."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if request.malformed or request.live_reading is EnumAttachReading.FAILED:
            return verdict.model_copy(update={"grade": EnumAttachGrade.DEGRADED})
        return verdict

    return faulty


def reports_projections_unattached_with_no_registry(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: with no live registry every projection is unattached."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if request.projections and not request.live_groups:
            return _with_dimension(verdict, "projection_attachment", status="DEGRADED")
        return verdict

    return faulty


def keeps_only_the_last_attempt(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a later attempt wipes what earlier ones reported."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        return await grade(
            request.model_copy(update={"attempts": request.attempts[-1:]})
        )

    return faulty


def _with_phase(
    verdict: ModelAttachGradingVerdict,
    phase: EnumContractAttachGatePhase,
    **changes: object,
) -> ModelAttachGradingVerdict:
    """``verdict`` with the gate moved to ``phase``."""
    gate = verdict.gate.model_copy(
        update={
            "phase": phase,
            "ready": phase is EnumContractAttachGatePhase.ATTACHED,
            **changes,
        }
    )
    return verdict.model_copy(update={"gate": gate})


def is_ready_once_one_contract_attached(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a not-ready contract beside an attached one reads ready."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        gate = verdict.gate
        if gate.not_ready_contracts and gate.attached_contracts:
            return _with_phase(verdict, EnumContractAttachGatePhase.ATTACHED)
        return verdict

    return faulty


def blocks_on_not_ready_while_one_is_pending(grade: AttachGrading) -> AttachGrading:
    """Planted fault: pending beside not-ready reads blocked."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if verdict.gate.not_ready_contracts:
            return _with_phase(verdict, EnumContractAttachGatePhase.BLOCKED)
        return verdict

    return faulty


def blocks_on_a_contract_that_is_not_required(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed contract that is not required blocks readiness."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        extra = tuple(
            r.contract_name
            for a in request.attempts
            for r in a.results
            if r.status is EnumContractAttachStatus.FAILED
            and r.contract_name not in verdict.gate.required_contracts
        )
        if extra:
            return _with_phase(
                verdict,
                EnumContractAttachGatePhase.BLOCKED,
                failed_contracts=(*verdict.gate.failed_contracts, *extra),
            )
        return verdict

    return faulty


def _rewrites_topics(
    grade: AttachGrading, rewrite: Callable[[tuple[str, ...]], tuple[str, ...]]
) -> AttachGrading:
    """``grade`` over contracts whose subscribe topics ``rewrite`` changed."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        contracts = tuple(
            c.model_copy(update={"subscribe_topics": rewrite(c.subscribe_topics)})
            for c in request.contracts
        )
        return await grade(request.model_copy(update={"contracts": contracts}))

    return faulty


def requires_every_topic_to_be_a_command(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a contract is required only if all its topics are commands."""
    return _rewrites_topics(
        grade,
        lambda topics: topics if set(topics) <= {COMMAND_TOPIC} else (EVENT_TOPIC,),
    )


def reads_only_the_first_topic(grade: AttachGrading) -> AttachGrading:
    """Planted fault: only the first subscribe topic is read."""
    return _rewrites_topics(grade, lambda topics: topics[:1])


def requires_a_contract_with_no_topic(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a contract that subscribes nothing is required."""
    return _rewrites_topics(grade, lambda topics: topics or (COMMAND_TOPIC,))


def takes_an_intent_for_a_command(grade: AttachGrading) -> AttachGrading:
    """Planted fault: an intent topic counts as a command topic."""
    return _rewrites_topics(
        grade,
        lambda topics: tuple(
            COMMAND_TOPIC if topic.split(".")[1] == "intent" else topic
            for topic in topics
        ),
    )


def _covers_by(grade: AttachGrading, key: str) -> AttachGrading:
    """``grade`` calling every group covered that shares ``key`` with a listed one."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        listed = {b.group_id for b in request.broker_groups}
        groups = request.live_groups
        covered_keys = {
            getattr(g, key) for g in groups if g.effective_group_id in listed
        }
        if groups and all(getattr(g, key) in covered_keys for g in groups):
            return _with_dimension(
                verdict,
                "topic_coverage",
                status="HEALTHY",
                detail=f"All {len(groups)} expected consumer group(s) covered",
            )
        return verdict

    return faulty


def covers_a_topic_by_any_of_its_groups(grade: AttachGrading) -> AttachGrading:
    """Planted fault: one live group covers its whole topic."""
    return _covers_by(grade, "topic")


def covers_a_contract_by_any_of_its_groups(grade: AttachGrading) -> AttachGrading:
    """Planted fault: one live group covers its whole contract."""
    return _covers_by(grade, "contract_name")


def _keeps_one_live_entry_per(grade: AttachGrading, key: str) -> AttachGrading:
    """``grade`` over a live registry holding one entry for each ``key``."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        kept = {getattr(g, key): g for g in request.live_groups}
        return await grade(
            request.model_copy(update={"live_groups": tuple(kept.values())})
        )

    return faulty


def keeps_one_entry_per_base_group(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the live registry holds one entry per base group."""
    return _keeps_one_live_entry_per(grade, "base_group_id")


def keeps_one_entry_per_topic(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the live registry holds one entry per topic."""
    return _keeps_one_live_entry_per(grade, "topic")


def keeps_one_entry_per_effective_id(grade: AttachGrading) -> AttachGrading:
    """Planted fault: two entries with one live id are counted once."""
    return _keeps_one_live_entry_per(grade, "effective_group_id")


def excuses_a_projection_with_any_idle_topic(grade: AttachGrading) -> AttachGrading:
    """Planted fault: one idle topic excuses the whole projection."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        kept = tuple(
            p
            for p in request.projections
            if not set(p.subscribe_topics) & set(request.idle_topics)
        )
        return await grade(request.model_copy(update={"projections": kept}))

    return faulty


def reads_a_textless_failure_as_an_answer(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failure with no text is no failure."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        update: dict[str, object] = {}
        for source in ("sync", "deadline"):
            failed = getattr(request, f"{source}_failure")
            if failed is not None and not failed.error_text:
                update[f"{source}_reading"] = EnumAttachReading.NOT_AVAILABLE
                update[f"{source}_failure"] = None
        return await grade(request.model_copy(update=update))

    return faulty


def drops_a_live_group_named_by_its_base_id(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a live id equal to the base id is thrown away."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        kept = tuple(
            g for g in request.live_groups if g.effective_group_id != g.base_group_id
        )
        return await grade(request.model_copy(update={"live_groups": kept}))

    return faulty


def compares_the_derived_id_over_the_live_one(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the derived id is compared where the live one belongs."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        derived = {
            (g.topic, g.base_group_id): g.effective_group_id
            for g in request.expected_groups
        }
        live = tuple(
            g.model_copy(
                update={
                    "effective_group_id": derived.get(
                        (g.topic, g.base_group_id), g.effective_group_id
                    )
                }
            )
            for g in request.live_groups
        )
        return await grade(request.model_copy(update={"live_groups": live}))

    return faulty


def reads_a_projection_with_any_attached_topic_as_attached(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: one attached topic is enough for a projection."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        attached = {group.topic for group in request.live_groups}
        return await grade(
            request.model_copy(
                update={
                    "projections": tuple(
                        p
                        for p in request.projections
                        if not attached.intersection(p.subscribe_topics)
                    )
                }
            )
        )

    return faulty


def caps_critical_beside_two_degraded_parts(grade: AttachGrading) -> AttachGrading:
    """Planted fault: two DEGRADED parts write DEGRADED over a CRITICAL whole."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if [d.status for d in verdict.dimensions].count("DEGRADED") >= 2:
            return verdict.model_copy(update={"grade": EnumAttachGrade.DEGRADED})
        return verdict

    return faulty


def answers_healthy_while_attachment_is_not_ready(
    grade: AttachGrading,
) -> AttachGrading:
    """Planted fault: an attachment that is not ready writes HEALTHY on the whole."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if not verdict.gate.ready:
            return verdict.model_copy(update={"grade": EnumAttachGrade.HEALTHY})
        return verdict

    return faulty


def forgives_a_failed_live_read_while_pending(grade: AttachGrading) -> AttachGrading:
    """Planted fault: a failed live read is forgiven while attachment is pending."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        if (
            request.live_reading is EnumAttachReading.FAILED
            and request.contracts
            and not request.attempts
        ):
            return verdict.model_copy(update={"grade": EnumAttachGrade.HEALTHY})
        return verdict

    return faulty


#: (check, planted fault, words of the assertion that turns it red)
def keeps_the_request_order_of_the_contracts(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the gate's name lists stand in the order of the request."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        order = [c.name for c in request.contracts]
        update = {
            field: tuple(sorted(getattr(verdict.gate, field), key=order.index))
            for field in (
                "required_contracts",
                "attached_contracts",
                "not_ready_contracts",
                "failed_contracts",
                "pending_contracts",
            )
        }
        return verdict.model_copy(
            update={"gate": verdict.gate.model_copy(update=update)}
        )

    return faulty


def leaves_the_exclusions_unsorted(grade: AttachGrading) -> AttachGrading:
    """Planted fault: the exclusions stand in the order of the request."""

    async def faulty(request: ModelAttachGradingRequest) -> ModelAttachGradingVerdict:
        verdict = await grade(request)
        order = [e.contract_name for e in request.exclusions]
        kept = tuple(
            sorted(
                verdict.gate.excluded_contracts,
                key=lambda e: order.index(e.contract_name),
            )
        )
        gate = verdict.gate.model_copy(update={"excluded_contracts": kept})
        return verdict.model_copy(update={"gate": gate})

    return faulty


POINT_FAULTS = (
    (
        "check_the_gate_lists_are_sorted_whatever_order_the_request_gives",
        keeps_the_request_order_of_the_contracts,
        "required_contracts not sorted",
    ),
    (
        "check_the_gate_lists_are_sorted_whatever_order_the_request_gives",
        leaves_the_exclusions_unsorted,
        "excluded_contracts not sorted",
    ),
    (
        "check_edge_case_a_projection_with_one_unattached_topic_is_unattached",
        reads_a_projection_with_any_attached_topic_as_attached,
        "All 0 declared",
    ),
    (
        "check_edge_case_one_attached_and_one_idle_topic_is_unattached",
        excuses_a_projection_with_any_idle_topic,
        "idle",
    ),
    (
        "check_edge_case_critical_outlasts_two_degraded_parts",
        caps_critical_beside_two_degraded_parts,
        "two DEGRADED parts lowered CRITICAL",
    ),
    (
        "check_edge_case_critical_outlasts_attachment_that_is_not_ready",
        answers_healthy_while_attachment_is_not_ready,
        "not-ready attachment lowered CRITICAL",
    ),
    (
        "check_expected_groups_stand_when_the_live_registry_is_empty",
        puts_live_groups_in_place_of_expected,
        "broker dimensions",
    ),
    (
        "check_live_groups_are_the_coverage_set_when_there_are_any",
        counts_the_expected_groups_over_the_live_ones,
        "broker dimensions",
    ),
    (
        "check_the_effective_group_id_is_the_one_compared",
        compares_the_base_id_with_the_broker,
        "no active consumer group",
    ),
    (
        "check_the_effective_group_id_is_the_one_compared",
        names_the_base_id_for_the_effective_one,
        "broker dimensions",
    ),
    (
        "check_the_uncovered_detail_is_exact_at_ten_and_eleven",
        writes_one_broker_grade_on_the_other,
        "broker dimensions",
    ),
    (
        "check_the_uncovered_detail_is_exact_at_ten_and_eleven",
        grades_ten_uncovered_as_critical,
        "broker dimensions",
    ),
    (
        "check_each_broker_state_is_graded_in_its_own_dimension",
        folds_the_broker_dimensions_into_one,
        "broker dimensions",
    ),
    (
        "check_each_broker_state_is_graded_in_its_own_dimension",
        reads_an_unknown_group_as_stable,
        "broker dimensions",
    ),
    (
        "check_an_unavailable_broker_says_why",
        gives_one_reason_for_an_unavailable_broker,
        "broker dimensions",
    ),
    (
        "check_a_read_failure_is_carried_in_the_detail",
        replaces_the_failure_text,
        "could not be read",
    ),
    (
        "check_a_read_failure_is_carried_in_the_detail",
        replaces_the_failure_type,
        "broker dimensions",
    ),
    (
        "check_the_unchanged_details_are_exact",
        reads_a_missing_sync_source_as_empty,
        "no consumer groups attached yet",
    ),
    (
        "check_the_unchanged_details_are_exact",
        drops_the_orphan_names,
        "abandoned dispatch",
    ),
    (
        "check_a_failed_rejoin_with_no_stall_is_critical",
        forgives_a_failed_rejoin_with_no_stall,
        "group",
    ),
    (
        "check_a_deferred_contract_blocks_only_when_it_was_tried",
        lets_a_deferral_hide_a_failed_attempt,
        "phase",
    ),
    (
        "check_a_pending_contract_outranks_a_failed_one",
        puts_blocked_ahead_of_pending,
        "phase",
    ),
    (
        "check_both_sources_of_exclusions_count",
        counts_only_the_interleave_exclusions,
        "required_contracts",
    ),
    (
        "check_retries_move_a_deferred_contract_both_ways",
        lists_an_attached_deferred_contract_as_required,
        "required_contracts",
    ),
    (
        "check_the_gate_before_any_result_is_wiring_in_progress",
        opens_the_gate_before_any_result,
        "phase",
    ),
    (
        "check_edge_case_three_degraded_parts_stay_degraded",
        adds_degraded_parts_into_critical,
        "whole grade",
    ),
    (
        "check_edge_case_critical_outlasts_a_bad_live_reading",
        caps_the_whole_beside_a_bad_reading,
        "CRITICAL lowered",
    ),
    (
        "check_edge_case_a_projection_with_no_live_registry_is_stated",
        reports_projections_unattached_with_no_registry,
        "unobservable projection failed",
    ),
    (
        "check_edge_case_a_retry_keeps_the_contracts_it_does_not_name",
        keeps_only_the_last_attempt,
        "^phase ",
    ),
    (
        "check_edge_case_one_unattached_beside_an_attached_one_blocks",
        is_ready_once_one_contract_attached,
        "^phase ",
    ),
    (
        "check_edge_case_pending_outranks_not_ready",
        blocks_on_not_ready_while_one_is_pending,
        "^phase ",
    ),
    (
        "check_edge_case_a_contract_that_is_not_required_never_blocks",
        blocks_on_a_contract_that_is_not_required,
        "^phase ",
    ),
    (
        "check_edge_case_a_command_topic_beside_an_event_topic_is_enough",
        requires_every_topic_to_be_a_command,
        "^phase ",
    ),
    (
        "check_edge_case_a_command_topic_listed_second_is_read",
        reads_only_the_first_topic,
        "^phase ",
    ),
    (
        "check_edge_case_a_contract_with_no_topic_is_not_required",
        requires_a_contract_with_no_topic,
        "^phase ",
    ),
    (
        "check_edge_case_an_intent_only_contract_is_not_required",
        takes_an_intent_for_a_command,
        "^phase ",
    ),
    (
        "check_edge_case_two_contracts_on_one_topic_are_each_covered",
        covers_a_topic_by_any_of_its_groups,
        "broker dimensions",
    ),
    (
        "check_edge_case_each_topic_of_one_contract_is_covered",
        covers_a_contract_by_any_of_its_groups,
        "broker dimensions",
    ),
    (
        "check_edge_case_one_base_group_on_two_topics_is_two_entries",
        keeps_one_entry_per_base_group,
        "broker dimensions",
    ),
    (
        "check_edge_case_two_base_groups_on_one_topic_are_two_entries",
        keeps_one_entry_per_topic,
        "broker dimensions",
    ),
    (
        "check_edge_case_a_projection_with_one_idle_topic_is_still_missing",
        excuses_a_projection_with_any_idle_topic,
        "idle",
    ),
    (
        "check_edge_case_a_failed_read_with_no_text_is_degraded",
        reads_a_textless_failure_as_an_answer,
        "textless failure",
    ),
    (
        "check_edge_case_a_live_group_named_by_its_base_id_is_compared",
        drops_a_live_group_named_by_its_base_id,
        "broker dimensions",
    ),
    (
        "check_edge_case_the_live_id_stands_when_it_differs_from_the_derived_one",
        compares_the_derived_id_over_the_live_one,
        "broker dimensions",
    ),
    (
        "check_edge_case_two_entries_may_share_one_live_id",
        keeps_one_entry_per_effective_id,
        "broker dimensions",
    ),
)

DIFFERENCE_FAULTS = (
    (
        "check_difference_a_failed_live_read_is_degraded",
        forgives_a_failed_live_read_while_pending,
        "beside a pending attachment",
    ),
    (
        "check_difference_a_malformed_entry_never_lowers_a_critical_grade",
        caps_the_whole_beside_a_bad_reading,
        "lowered CRITICAL",
    ),
    (
        "check_difference_a_malformed_sync_entry_is_a_failed_read",
        drops_malformed_entries,
        "malformed sync entry graded",
    ),
    (
        "check_difference_a_malformed_deadline_reading_is_a_failed_read",
        drops_malformed_entries,
        "malformed deadline reading graded",
    ),
    (
        "check_difference_a_malformed_live_entry_is_a_failed_read",
        drops_malformed_entries,
        "malformed live entry graded",
    ),
    (
        "check_difference_a_failed_live_read_is_degraded",
        falls_back_silently_on_a_failed_live_read,
        "failed live read graded",
    ),
    (
        "check_difference_a_waiting_contract_is_never_counted_missing",
        excuses_only_the_idle_topics,
        "waiting contract counted missing",
    ),
    (
        "check_difference_a_waiting_contract_is_never_counted_missing",
        excuses_every_expected_group,
        "waiting contract counted missing",
    ),
)

#: What the old code does where a named difference is checked.
OLD_CODE_RED: dict[str, tuple[type[Exception], str]] = {
    "check_difference_a_malformed_entry_never_lowers_a_critical_grade": (
        AttributeError,
        "no attribute 'ready'",
    ),
    "check_difference_a_malformed_sync_entry_is_a_failed_read": (
        AttributeError,
        "no attribute 'ready'",
    ),
    "check_difference_a_malformed_deadline_reading_is_a_failed_read": (
        AttributeError,
        "no attribute 'orphaned_dispatches'",
    ),
    "check_difference_a_malformed_live_entry_is_a_failed_read": (
        AssertionError,
        "malformed live entry graded HEALTHY",
    ),
    "check_difference_a_failed_live_read_is_degraded": (
        AssertionError,
        "failed live read graded HEALTHY",
    ),
    "check_difference_a_waiting_contract_is_never_counted_missing": (
        AssertionError,
        "waiting contract counted missing",
    ),
}


PLANTED_FAULTS = {
    "check_one_group_that_is_not_ready_is_critical": (
        ignores_a_group_that_is_not_ready,
        "not-ready group not CRITICAL",
    ),
    "check_a_stall_inside_its_window_is_named_but_no_fault": (
        fails_a_stall_inside_its_window,
        "stall inside its window faulted",
    ),
    "check_the_window_is_an_exact_limit": (
        forgives_a_stall_at_its_window,
        "stall equal to the window not CRITICAL",
    ),
    "check_a_failed_rejoin_is_a_fault_inside_the_window": (
        forgets_a_failed_rejoin,
        "failed rejoin not CRITICAL",
    ),
    "check_a_transport_that_cannot_answer_is_stated_and_not_failed": (
        fails_a_transport_that_cannot_answer,
        "unanswering transport failed",
    ),
    "check_a_failed_sync_read_is_degraded": (
        grades_a_failed_sync_read_healthy,
        "failed sync read not DEGRADED",
    ),
    "check_a_failed_deadline_read_is_degraded": (
        grades_a_failed_deadline_read_healthy,
        "failed deadline read not DEGRADED",
    ),
    "check_a_failed_broker_read_is_degraded": (
        grades_a_failed_broker_read_healthy,
        "failed broker read not DEGRADED",
    ),
    "check_the_worst_grade_wins": (
        takes_the_best_grade_for_the_worst,
        "worst grade lost",
    ),
    "check_the_orphan_limit_is_an_exact_limit": (
        raises_the_orphan_limit_by_one,
        "orphan limit not CRITICAL",
    ),
    "check_orphans_past_the_grace_do_not_degrade": (
        degrades_orphans_past_the_grace,
        "orphan past grace degrades",
    ),
    "check_a_group_the_broker_holds_empty_is_not_healthy": (
        reads_an_empty_group_as_stable,
        "empty group not DEGRADED",
    ),
    "check_more_than_ten_uncovered_topics_is_critical": (
        never_grades_coverage_critical,
        "eleven uncovered not CRITICAL",
    ),
    "check_a_contract_waiting_for_its_first_record_is_never_missing": (
        counts_a_waiting_contract_as_missing,
        "waiting projection missing",
    ),
    "check_a_projection_that_is_not_waiting_is_missing": (
        excuses_every_projection,
        "lost projection not named",
    ),
    "check_only_contracts_that_take_commands_are_required": (
        requires_every_contract,
        "required set wrong",
    ),
    "check_a_required_contract_with_no_result_blocks": (
        reads_no_result_as_attached,
        "no result read as ready",
    ),
    "check_the_newest_attach_attempt_wins": (
        keeps_the_first_attach_attempt,
        "newest attempt lost",
    ),
    "check_an_exclusion_never_hides_a_tried_contract": (
        lets_an_exclusion_hide_a_tried_contract,
        "tried contract hidden",
    ),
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
        ModelAttachGradingRequest(live_groups=covered(1, "STABLE")[0] * 2)
    with pytest.raises(ValidationError, match="doubled"):
        ModelAttachGradingRequest(broker_groups=covered(1, "STABLE")[1] * 2)


#: Every dimension a verdict may carry, and the shape of each detail it gives.
#: ``{...}`` is a value; lists are joined by the separator of their own shape.
DETAIL_STRINGS: dict[str, dict[str, str]] = {
    "consumer_sync": {
        "not_available": "consumer-group sync reporting is not available on this transport",
        "read_failed": "consumer-group sync could not be read: {error_text}",
        "no_groups": "no consumer groups attached yet",
        "in_sync": "{count} consumer group(s) in sync; max lag {max_lag} record(s), "
        "last advance {min_advance}s ago{held}",
        "out_of_sync": "{out} of {count} consumer group(s) out of sync: {groups}{held}",
    },
    "dispatch_deadline": {
        "not_available": "per-dispatch deadline reporting is not available on this transport",
        "read_failed": "abandoned dispatches could not be read: {error_text}",
        "answered": "{orphaned} abandoned dispatch(es) still running (limit {limit}, "
        "deadline {deadline}s, {expired} expired since start){orphans}",
    },
    "consumer_coverage": {
        "no_address": "No bootstrap_servers configured — consumer checks skipped",
        "no_client": "confluent-kafka not installed — consumer checks skipped",
        "read_failed": "Admin client error: {error_type}",
    },
    "empty_consumer_groups": {
        "some_empty": "{empty}/{listed} consumer groups are Empty",
        "none_empty": "All {listed} consumer groups active",
    },
    "topic_coverage": {
        "uncovered": "{count} subscribe topic(s) have no active consumer group: {items}",
        "covered": "All {count} expected consumer group(s) covered",
    },
    "projection_attachment": {
        "no_registry": "no live subscription registry available — projection "
        "attachment UNKNOWN (not asserted healthy)",
        "unattached": "{unattached}/{total} declared projection(s) have no attached "
        "consumer and persist nothing: {names}{dormant}",
        "all_attached": "All {total} declared projection(s) attached{dormant}",
        "attached_beside_dormant": "{attached} of {total} declared projection(s) "
        "attached{dormant}",
    },
}

#: The parts the shapes above are built from.
DETAIL_PARTS: dict[str, str] = {
    "consumer_sync group": "{consumer_group} lag={backlog} stalled={stalled}s of "
    "{window}s window last_advance={advance}s reason={reason}{rejoin}",
    "consumer_sync rejoin": " rejoin_failed(attempts={rejoin_count})",
    "consumer_sync held": "; {count} group(s) carrying a stall held inside the "
    "window: {groups}",
    "consumer_sync groups": "joined by '; ', 5 named, then '+{more} more'",
    "dispatch_deadline orphans": ": {names}, joined by '; ', 3 named, then "
    "'+{more} more'",
    "topic_coverage item": "{topic} ({name}: {effective_group_id}), where name is "
    "the contract name of a derived group and the base group id of a live one",
    "topic_coverage items": "joined by ', ', 5 named, then ' … +{more} more'",
    "projection_attachment names": "sorted, joined by ', ', then ', +{more} more' "
    "past the monitor's cap on named projections",
    "projection_attachment dormant": "; {count} dormant by lazy start, attached on "
    "their first request (OMN-26316): {names}",
}


#: The records of the running code that the request holds or the verdict is built of.
IMPORTED_RECORDS: tuple[type[BaseModel], ...] = (
    ModelConsumerSyncStatus,
    ModelDispatchDeadlineStatus,
    ModelProjectionContractRef,
    ModelContractAttachResult,
    ModelContractAttachExclusion,
    ModelRuntimeHealthDimension,
    ModelContractAttachGateStatus,
)
#: The two a grading builds itself.
BUILT_RECORDS = (ModelRuntimeHealthDimension, ModelContractAttachGateStatus)
IMPORTED_ENUMS: tuple[type[Enum], ...] = (
    EnumConsumerStallReason,
    EnumContractAttachStatus,
    EnumContractAttachExclusionReason,
    EnumContractAttachGatePhase,
)
DIMENSION_ORDER = (
    "consumer_coverage",
    "empty_consumer_groups",
    "topic_coverage",
    "projection_attachment",
    "consumer_sync",
    "dispatch_deadline",
)
MAX_NAMED_UNCOVERED = 5

#: How the values of the detail strings are written. Each is held by a
#: ``test_old_code_signature_list_*`` test against the running code.
TEXT_FACTS: dict[str, str] = {
    "dimension status": "a dimension's status is the text value of an EnumAttachGrade member",
    "dimension order": "the tuple keeps this order, a dimension that is not given is "
    "left out: " + ", ".join(DIMENSION_ORDER),
    "seconds": "{deadline}, {stalled}, {window}, {advance} and {min_advance} are "
    "written with the format spec .0f (whole seconds, a half goes to the even "
    "number); each source field is required, so there is no missing form",
    "dispatch_deadline fields": "{orphaned}=orphaned_dispatches, {limit}=orphan_limit, "
    "{deadline}=deadline_seconds, {expired}=deadline_expiries_total, {names}=orphans",
    "consumer_sync fields": "{backlog}=backlog_records, {stalled}=stalled_seconds, "
    "{window}=unready_after_seconds, {advance}=seconds_since_last_record, "
    "{reason}=reason.value, {rejoin_count}=rejoin_count, {rejoin} only when "
    "last_rejoin_failed; {max_lag}=largest backlog_records, {min_advance}=smallest "
    "seconds_since_last_record",
    "failures": "{error_text}=the failure's error_text, {error_type}=its error_type",
    "consumer_sync order": f"groups keep the order of sync_groups; the first "
    f"{_MAX_NAMED_SYNC} are named; the held list takes the first {_MAX_NAMED_SYNC} "
    "and has no '+{more} more'",
    "dispatch_deadline order": f"orphans keep their order; the first "
    f"{_MAX_NAMED_ORPHANS} are named",
    "topic_coverage order": "live groups keep the order of live_groups; the groups "
    "of expected_groups are grouped by contract_name, contracts in order of first appearance, "
    f"topics in their own order; the first {MAX_NAMED_UNCOVERED} are named",
    "projection_attachment order": f"unattached names and dormant names are values "
    f"of projections.name (awaiting_first_request holds the dormant ones); each is "
    f"sorted, and each is cut after the first {MAX_NAMED_PROJECTIONS}",
    "empty parts": "{orphans}, {held}, {dormant} and {rejoin} are each the empty "
    "string when they have nothing to show",
    "what the request refuses": "a source's failure is set exactly when its reading "
    "is FAILED; a source carries data or a malformed entry only when its reading is "
    "ANSWERED; an ANSWERED deadline reading without deadline_status carries a "
    "malformed entry of source DEADLINE",
    "attempts order": "attempts stand in time order: the boot's first, the newest last",
    "broker address": "broker_reading NOT_AVAILABLE with broker_client_missing False "
    "means no address was given; broker_client_missing True means the client library "
    "is not installed",
    "broker source": "EnumReadingSource has no member for the broker reading, so no "
    "malformed entry can name it",
    "counts of consumer_sync": "{count} is a number of entries of sync_groups; in "
    "the held part, of those of them that are held",
    "counts of topic_coverage": "{count} is a number of entries of expected_groups "
    "and live_groups; in the uncovered detail, of those with no active group",
    "counts of the broker listing": "{listed} is the number of entries of "
    "broker_groups; {empty} is counted from broker_groups (group_id and state) and "
    "expected_groups (effective_group_id)",
    "counts of projection_attachment": "{total} is counted from projections and "
    "idle_topics; {attached}, and {count} of the dormant part, from projections, "
    "idle_topics and awaiting_first_request",
    "attach result readiness": "the grading does not read "
    "ModelContractAttachResult.readiness, so the types it holds are not listed",
}


def _type_name(annotation: object) -> str:
    kind = inspect.formatannotation(annotation)
    return re.sub(r"\b(?:[a-z_0-9]+\.)+(?=[A-Z])", "", kind)


def _default_text(info: FieldInfo) -> str:
    if info.is_required():
        return "required"
    if info.default_factory is not None:
        return f"default {info.default_factory.__name__}()"
    if isinstance(info.default, Enum):
        return f"default {type(info.default).__name__}.{info.default.name}"
    return f"default {info.default!r}"


def _record_lines(record: type[BaseModel]) -> list[str]:
    lines = [
        f"{field}: {_type_name(info.annotation)}  ({_default_text(info)})"
        for field, info in record.model_fields.items()
    ]
    for name, value in vars(record).items():
        if isinstance(value, property) and value.fget is not None:
            returns = inspect.signature(value.fget).return_annotation
            lines.append(f"{name} -> {returns}  (read-only property)")
    return lines


def _gate_orders() -> dict[str, str]:
    """The order of each tuple of the gate status, read from the running gate."""
    outcomes = tuple(
        (name, status)
        for status in EnumContractAttachStatus
        for name in (f"z-{status.value}", f"a-{status.value}")
    )
    pending, excluded = ("z-pending", "a-pending"), ("z-excluded", "a-excluded")
    gate = ContractAttachReadinessGate(
        (*(name for name, _ in outcomes), *pending, *excluded)
    )
    gate.exclude(
        tuple(
            exclusion(name, EnumContractAttachExclusionReason.NOT_WIRED)
            for name in excluded
        )
    )
    gate.record(attempt(*outcomes).results)
    status = gate.status()
    orders: dict[str, str] = {}
    for field, info in ModelContractAttachGateStatus.model_fields.items():
        if get_origin(info.annotation) is not tuple:
            continue
        keys = [
            getattr(value, "contract_name", value) for value in getattr(status, field)
        ]
        assert len(keys) > 1, f"{field}: the order cannot be read"
        orders[field] = (
            "sorted by contract name" if keys == sorted(keys) else "not sorted"
        )
    return orders


def _signature_list() -> str:
    """The public records and callable a replacement offers, read from the code."""
    lines = [
        "# Signatures of the consumer attach verdict",
        "",
        "Records: module `tests.helpers.consumer_attach_verdict_records`.",
        "",
        "```text",
        "async def grade(request: ModelAttachGradingRequest) "
        "-> ModelAttachGradingVerdict",
        "```",
    ]
    for name in (
        "EnumAttachReading",
        "EnumReadingSource",
        "EnumAttachGrade",
        "ModelAttachReadFailure",
        "ModelMalformedEntry",
        "ModelExpectedGroup",
        "ModelBrokerGroup",
        "ModelAttachContractFacts",
        "ModelAttachAttempt",
        "ModelAttachGradingRequest",
        "ModelAttachGradingVerdict",
    ):
        record = getattr(records, name)
        lines += ["", f"## {name}", "", "```text"]
        if issubclass(record, StrEnum):
            lines += [f"{member.name} = {member.value!r}" for member in record]
        else:
            lines += _record_lines(record)
        lines.append("```")
    lines += [
        "",
        "## Records of the running code",
    ]
    for imported in IMPORTED_RECORDS:
        lines += [
            "",
            f"### {imported.__name__}",
            "",
            f"Module `{imported.__module__}`.",
        ]
        if imported in BUILT_RECORDS:
            words = ", ".join(f"{field}=..." for field in imported.model_fields)
            lines.append(f"Built as `{imported.__name__}({words})`.")
        lines += ["", "```text", *_record_lines(imported), "```"]
    lines += ["", "## Order of the gate status tuples", ""]
    lines += [f"- {field}: {order}" for field, order in _gate_orders().items()]
    lines += ["", "## Enums of the running code"]
    for enum in IMPORTED_ENUMS:
        lines += [
            "",
            f"### {enum.__name__}",
            "",
            f"Module `{enum.__module__}`.",
            "",
            "```text",
            *(f"{member.name} = {member.value!r}" for member in enum),
            "```",
        ]
    lines += ["", "## Dimension names and detail strings"]
    for name, shapes in DETAIL_STRINGS.items():
        lines += ["", f"### {name}", "", "```text"]
        lines += [f"{key}: {shape!r}" for key, shape in shapes.items()]
        lines.append("```")
    lines += ["", "## Parts of the detail strings", "", "```text"]
    lines += [f"{key}: {shape!r}" for key, shape in DETAIL_PARTS.items()]
    lines.append("```")
    lines += ["", "## How the text is written", ""]
    lines += [f"- {key}: {fact}" for key, fact in TEXT_FACTS.items()]
    return "\n".join(lines) + "\n"


def test_old_code_signature_list_matches_the_records() -> None:
    """The list beside the checks names each record, field, type and order."""
    assert SIGNATURES.read_text() == _signature_list()


@pytest.mark.asyncio
async def test_old_code_every_detail_has_a_listed_shape() -> None:
    """Each detail the old code gives in any check is one of the listed strings."""
    seen: set[tuple[str, str]] = set()

    async def recording(
        request: ModelAttachGradingRequest,
    ) -> ModelAttachGradingVerdict:
        verdict = await grade_with_old_code(request)
        seen.update((d.name, d.detail) for d in verdict.dimensions)
        return verdict

    checks = ConsumerAttachVerdictChecks(recording)
    for check_name in CHECK_NAMES:
        await getattr(checks, check_name)()
    assert {name for name, _ in seen} == set(DETAIL_STRINGS)
    for name, detail in sorted(seen):
        patterns = (
            re.sub(r"\\\{\w+\\\}", ".*", re.escape(shape))
            for shape in DETAIL_STRINGS[name].values()
        )
        assert any(re.fullmatch(p, detail) for p in patterns), f"{name}: {detail}"


@pytest.mark.asyncio
async def test_old_code_signature_list_dimension_status_and_order() -> None:
    """A dimension's status is a grade's text value, and the tuple has one order."""
    status = ModelRuntimeHealthDimension.model_fields["status"].annotation
    assert set(get_args(status)) == {grade.value for grade in EnumAttachGrade}
    expected, listed = covered(1, "STABLE")
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            expected_groups=expected, live_groups=expected, broker_groups=listed
        )
    )
    unaddressed = await grade_with_old_code(
        ModelAttachGradingRequest(broker_reading=EnumAttachReading.NOT_AVAILABLE)
    )
    for seen in (verdict, unaddressed):
        names = [d.name for d in seen.dimensions]
        assert names == [n for n in DIMENSION_ORDER if n in names]


@pytest.mark.asyncio
async def test_old_code_signature_list_sync_text() -> None:
    """The order, cut and rounding of the consumer_sync detail."""
    faulted = tuple(
        sync_group(f"g{i}", stalled_seconds=601.5) for i in range(6, -1, -1)
    )
    detail = detail_of(
        await grade_with_old_code(ModelAttachGradingRequest(sync_groups=faulted)),
        "consumer_sync",
    )
    assert re.findall(r"(g\d) lag", detail) == ["g6", "g5", "g4", "g3", "g2"]
    assert detail.endswith("; +2 more")
    assert "stalled=602s of 600s window last_advance=602s" in detail
    held = tuple(sync_group(f"h{i}", stalled_seconds=10.5) for i in range(6, -1, -1))
    detail = detail_of(
        await grade_with_old_code(ModelAttachGradingRequest(sync_groups=held)),
        "consumer_sync",
    )
    assert re.findall(r"(h\d) lag", detail) == ["h6", "h5", "h4", "h3", "h2"]
    assert "more" not in detail
    assert "stalled=10s" in detail


@pytest.mark.asyncio
async def test_old_code_signature_list_deadline_text() -> None:
    """The fields that fill the dispatch_deadline detail, their order and rounding."""
    status = ModelDispatchDeadlineStatus(
        deadline_seconds=600.5,
        orphan_limit=4,
        orphaned_dispatches=5,
        degrading_orphans=0,
        deadline_expiries_total=9,
        oldest_orphan_age_seconds=700.0,
        orphans=("o5", "o4", "o3", "o2", "o1"),
    )
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            deadline_reading=EnumAttachReading.ANSWERED, deadline_status=status
        )
    )
    assert detail_of(verdict, "dispatch_deadline") == (
        "5 abandoned dispatch(es) still running (limit 4, deadline 600s, "
        "9 expired since start): o5; o4; o3; +2 more"
    )


@pytest.mark.asyncio
async def test_old_code_signature_list_coverage_order() -> None:
    """Expected groups are named by contract, live groups as they stand."""
    groups = tuple(
        expected_group(name, topic)
        for name, topic in (("z", "t1"), ("a", "t2"), ("z", "t3"))
    )
    for request, order in (
        (ModelAttachGradingRequest(expected_groups=groups), ["t1", "t3", "t2"]),
        (
            ModelAttachGradingRequest(expected_groups=groups, live_groups=groups),
            ["t1", "t2", "t3"],
        ),
    ):
        detail = detail_of(await grade_with_old_code(request), "topic_coverage")
        assert re.findall(r"(t\d) \(", detail) == order
    six = covered(MAX_NAMED_UNCOVERED + 1, "STABLE")[0]
    detail = detail_of(
        await grade_with_old_code(ModelAttachGradingRequest(expected_groups=six)),
        "topic_coverage",
    )
    assert detail.endswith(" … +1 more")


@pytest.mark.asyncio
async def test_old_code_signature_list_projection_order() -> None:
    """Unattached and dormant names are each sorted and each cut."""
    count = MAX_NAMED_PROJECTIONS + 2
    lost = [f"lost{i:02d}" for i in range(count)]
    dormant = [f"wait{i:02d}" for i in range(count)]
    group = expected_group("alpha", "topic-a")
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            expected_groups=(group,),
            live_groups=(group,),
            projections=tuple(
                projection(name, "t-none") for name in reversed(lost + dormant)
            ),
            awaiting_first_request=tuple(dormant),
        )
    )
    detail = detail_of(verdict, "projection_attachment")
    for names in (lost, dormant):
        cut = ", ".join(names[:MAX_NAMED_PROJECTIONS]) + ", +2 more"
        assert cut in detail, detail


@pytest.mark.asyncio
async def test_old_code_signature_list_attempts_and_broker_address() -> None:
    """The newest attempt stands last, and how no address differs from no client."""
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            contracts=(facts("a"),),
            attempts=(
                attempt(("a", EnumContractAttachStatus.FAILED)),
                attempt(("a", EnumContractAttachStatus.ATTACHED)),
            ),
        )
    )
    assert verdict.gate.attached_contracts == ("a",)
    for missing, shape in ((False, "no_address"), (True, "no_client")):
        verdict = await grade_with_old_code(
            ModelAttachGradingRequest(
                broker_reading=EnumAttachReading.NOT_AVAILABLE,
                broker_client_missing=missing,
            )
        )
        assert (
            detail_of(verdict, "consumer_coverage")
            == (DETAIL_STRINGS["consumer_coverage"][shape])
        )


@pytest.mark.asyncio
async def test_old_code_signature_list_empty_parts() -> None:
    """A part with nothing to show is left out of its detail."""
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            deadline_reading=EnumAttachReading.ANSWERED, deadline_status=deadline(0)
        )
    )
    assert detail_of(verdict, "dispatch_deadline").endswith("since start)")


def test_old_code_signature_list_gate_order() -> None:
    """Each of the six tuples of the gate status is listed as sorted."""
    orders = _gate_orders()
    assert len(orders) == 6
    listed = SIGNATURES.read_text()
    for field, order in orders.items():
        assert order == "sorted by contract name", field
        assert f"- {field}: {order}\n" in listed


@pytest.mark.asyncio
async def test_old_code_signature_list_count_sources() -> None:
    """The counts follow the record fields the list names for them."""
    expected, listed = covered(3, "STABLE")
    idle_group = listing(expected[0].effective_group_id, "EMPTY")
    verdict = await grade_with_old_code(
        ModelAttachGradingRequest(
            expected_groups=expected,
            live_groups=expected,
            broker_groups=(idle_group, *listed[1:], listing("other", "STABLE")),
            projections=(
                projection("on", expected[1].topic),
                projection("idle", "t-idle"),
                projection("waits", "t-none"),
            ),
            idle_topics=("t-idle",),
            awaiting_first_request=("waits",),
        )
    )
    assert detail_of(verdict, "empty_consumer_groups").startswith("1/4 ")
    assert detail_of(verdict, "topic_coverage").startswith("1 subscribe topic(s)")
    assert detail_of(verdict, "projection_attachment").startswith(
        "1 of 2 declared projection(s) attached; 1 dormant"
    )


@pytest.mark.asyncio
async def test_old_code_signature_list_readiness_is_not_read() -> None:
    """An attach result grades the same with and without its readiness."""
    bare = attempt(("a", EnumContractAttachStatus.ATTACHED))
    carrying = bare.model_copy(
        update={
            "results": tuple(
                r.model_copy(update={"readiness": ModelTopicSetReadiness()})
                for r in bare.results
            )
        }
    )
    seen = [
        await grade_with_old_code(
            ModelAttachGradingRequest(contracts=(facts("a"),), attempts=(one,))
        )
        for one in (bare, carrying)
    ]
    assert seen[0] == seen[1]


def test_old_code_signature_list_request_refusals() -> None:
    """The request refuses what the list says it refuses."""
    broken = failure("RuntimeError", "read failed")
    entry = ModelMalformedEntry(
        source=EnumReadingSource.DEADLINE, index=0, identity=None, detail="bad"
    )
    for fields in (
        {"deadline_reading": EnumAttachReading.FAILED},
        {"deadline_failure": broken},
        {"deadline_status": deadline(0)},
        {"malformed": (entry,)},
        {"deadline_reading": EnumAttachReading.ANSWERED},
    ):
        with pytest.raises(ValidationError):
            ModelAttachGradingRequest.model_validate(fields)


def test_old_code_signature_list_names_no_check_and_no_fault() -> None:
    """The list names no check, no planted fault and no other helper module."""
    hidden = {
        *CHECK_NAMES,
        *DIFFERENCE_NAMES,
        *(fault.__name__ for _, fault, _ in POINT_FAULTS),
        *(fault.__name__ for _, fault, _ in DIFFERENCE_FAULTS),
        *(fault.__name__ for fault, _ in PLANTED_FAULTS.values()),
        "consumer_attach_verdict_checks",
        "consumer_attach_verdict_old_code",
        "consumer_attach_verdict_reference",
        "grade_with_",
    }
    listed = SIGNATURES.read_text()
    assert [word for word in sorted(hidden) if word in listed] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", CHECK_NAMES)
async def test_planted_fault_turns_its_check_red(check_name: str) -> None:
    """Each check has a planted fault that turns it red (OMN-28647 AC2)."""
    faults = [(f, words) for c, f, words in POINT_FAULTS if c == check_name]
    if check_name in PLANTED_FAULTS:
        faults.append(PLANTED_FAULTS[check_name])
    assert faults, f"no planted fault for {check_name}"
    for fault, words in faults:
        checks = ConsumerAttachVerdictChecks(fault(grade_with_old_code))
        with pytest.raises(AssertionError, match=words):
            await getattr(checks, check_name)()


def test_planted_fault_table_covers_every_check() -> None:
    """A check without a planted fault is refused (OMN-28647 AC2)."""
    named = {*PLANTED_FAULTS, *(c for c, _, _ in POINT_FAULTS)}
    assert sorted(named) == list(CHECK_NAMES)
    assert sorted({c for c, _, _ in DIFFERENCE_FAULTS}) == list(DIFFERENCE_NAMES)


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_named_difference_is_red_on_the_old_code(check_name: str) -> None:
    """The old code fails the check for the named reason (OMN-28647 AC4)."""
    error, words = OLD_CODE_RED[check_name]
    checks = ConsumerAttachVerdictDifferenceChecks(grade_with_old_code)
    with pytest.raises(error, match=words):
        await getattr(checks, check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize("check_name", DIFFERENCE_NAMES)
async def test_named_difference_is_green_on_the_reference(check_name: str) -> None:
    """The independent reference passes the check (OMN-28647 AC4)."""
    checks = ConsumerAttachVerdictDifferenceChecks(grade_with_reference)
    await getattr(checks, check_name)()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check_name", "fault", "words"),
    DIFFERENCE_FAULTS,
    ids=[f"{c}-{f.__name__}" for c, f, _ in DIFFERENCE_FAULTS],
)
async def test_named_difference_is_red_on_a_planted_fault(
    check_name: str,
    fault: Callable[[AttachGrading], AttachGrading],
    words: str,
) -> None:
    """The check refuses a wrong version of the reference (OMN-28647 AC4)."""
    checks = ConsumerAttachVerdictDifferenceChecks(fault(grade_with_reference))
    with pytest.raises(AssertionError, match=words):
        await getattr(checks, check_name)()


def _verdict_with_dimensions(*names: str) -> ModelAttachGradingVerdict:
    """A record holding ``names``, built past its own refusal of doubled names."""
    dimensions = tuple(
        ModelRuntimeHealthDimension(name=n, status="HEALTHY", detail=f"part {i}")
        for i, n in enumerate(names)
    )
    return ModelAttachGradingVerdict.model_construct(dimensions=dimensions)


def test_old_code_dimension_is_found_by_its_name() -> None:
    """The lookup returns the one dimension of that name (OMN-28647 AC1)."""
    verdict = _verdict_with_dimensions("consumer_sync", "topic_coverage")
    assert dimension_named(verdict, "topic_coverage").detail == "part 1"
    assert find_dimension(verdict, "dispatch_deadline") is None


def test_old_code_dimension_that_is_absent_is_refused() -> None:
    """A check asking for a dimension that is not there fails (OMN-28647 AC1)."""
    verdict = _verdict_with_dimensions("consumer_sync")
    with pytest.raises(AssertionError, match="no topic_coverage dimension"):
        dimension_named(verdict, "topic_coverage")


@pytest.mark.parametrize("lookup", [find_dimension, dimension_named])
def test_old_code_dimension_name_that_stands_twice_is_refused(
    lookup: Callable[[ModelAttachGradingVerdict, str], object],
) -> None:
    """Neither lookup takes the first of two of one name (OMN-28647 AC1)."""
    verdict = _verdict_with_dimensions("topic_coverage", "topic_coverage")
    with pytest.raises(AssertionError, match="2 topic_coverage dimensions"):
        lookup(verdict, "topic_coverage")

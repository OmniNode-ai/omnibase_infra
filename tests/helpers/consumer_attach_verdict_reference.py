# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An independent reference for the named differences (OMN-28647)."""

from __future__ import annotations

from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.enums.enum_contract_attach_gate_phase import (
    EnumContractAttachGatePhase,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachGrade,
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    ModelMalformedEntry,
)

_INACTIVE = frozenset({"EMPTY", "DEAD", "UNKNOWN"})
_RANK = {
    EnumAttachGrade.HEALTHY: 0,
    EnumAttachGrade.DEGRADED: 1,
    EnumAttachGrade.CRITICAL: 2,
}


def _dim(
    name: str, status: EnumAttachGrade, detail: str
) -> ModelRuntimeHealthDimension:
    return ModelRuntimeHealthDimension(name=name, status=status.value, detail=detail)


def _malformed(
    request: ModelAttachGradingRequest, source: EnumReadingSource
) -> list[ModelMalformedEntry]:
    return [m for m in request.malformed if m.source is source]


def _identity(entry: ModelMalformedEntry) -> str:
    return entry.identity if entry.identity is not None else entry.detail


def _malformed_text(entries: list[ModelMalformedEntry]) -> str:
    return "; ".join(f"{_identity(m)}: {m.detail}" for m in entries)


async def grade_with_reference(
    request: ModelAttachGradingRequest,
) -> ModelAttachGradingVerdict:
    not_ready = [
        g
        for g in request.sync_groups
        if g.last_rejoin_failed or g.stalled_seconds >= g.unready_after_seconds
    ]
    sync_malformed = _malformed(request, EnumReadingSource.SYNC)
    if not_ready:
        sync_status = EnumAttachGrade.CRITICAL
        sync_detail = "not ready: " + ", ".join(
            f"{g.consumer_group} ({g.topic})" for g in not_ready
        )
    elif request.sync_reading is EnumAttachReading.FAILED or sync_malformed:
        sync_status = EnumAttachGrade.DEGRADED
        parts = []
        if request.sync_failure is not None:
            parts.append(request.sync_failure.error_text)
        if sync_malformed:
            parts.append(_malformed_text(sync_malformed))
        sync_detail = "; ".join(parts) or "consumer sync degraded"
    else:
        sync_status = EnumAttachGrade.HEALTHY
        sync_detail = "all consumer groups ready"
    dimensions = [_dim("consumer_sync", sync_status, sync_detail)]

    deadline_malformed = _malformed(request, EnumReadingSource.DEADLINE)
    reading = request.deadline_status
    deadline_status = EnumAttachGrade.HEALTHY
    if reading is not None and reading.orphaned_dispatches >= reading.orphan_limit:
        deadline_status = EnumAttachGrade.CRITICAL
    elif reading is not None and reading.degrading_orphans > 0:
        deadline_status = EnumAttachGrade.DEGRADED
    if (
        request.deadline_reading is EnumAttachReading.FAILED or deadline_malformed
    ) and deadline_status is EnumAttachGrade.HEALTHY:
        deadline_status = EnumAttachGrade.DEGRADED
    parts = []
    if request.deadline_failure is not None:
        parts.append(request.deadline_failure.error_text)
    if deadline_malformed:
        parts.append(_malformed_text(deadline_malformed))
    dimensions.append(
        _dim(
            "dispatch_deadline",
            deadline_status,
            "; ".join(parts) or "dispatch deadline healthy",
        )
    )

    live_malformed = _malformed(request, EnumReadingSource.LIVE)
    if request.live_reading is EnumAttachReading.FAILED or live_malformed:
        parts = []
        if request.live_failure is not None:
            parts.append(
                f"{request.live_failure.error_type}: {request.live_failure.error_text}"
            )
        if live_malformed:
            parts.append(_malformed_text(live_malformed))
        dimensions.append(
            _dim("consumer_coverage", EnumAttachGrade.DEGRADED, "; ".join(parts))
        )
    else:
        dimensions.append(
            _dim(
                "consumer_coverage",
                EnumAttachGrade.HEALTHY,
                "live consumer registry healthy",
            )
        )

    groups = request.live_groups if request.live_groups else request.expected_groups
    active = {g.group_id for g in request.broker_groups if g.state not in _INACTIVE}
    missing = [
        g
        for g in groups
        if g.contract_name not in request.awaiting_first_request
        and g.topic not in request.idle_topics
        and g.effective_group_id not in active
    ]
    if not missing:
        dimensions.append(
            _dim("topic_coverage", EnumAttachGrade.HEALTHY, "all topics covered")
        )
    else:
        status = (
            EnumAttachGrade.CRITICAL if len(missing) > 10 else EnumAttachGrade.DEGRADED
        )
        named = ", ".join(
            f"{g.topic} ({g.contract_name}: {g.effective_group_id})" for g in missing
        )
        dimensions.append(
            _dim(
                "topic_coverage",
                status,
                f"{len(missing)} subscribe topic(s) have no active consumer group: {named}",
            )
        )

    grade = max((EnumAttachGrade(d.status) for d in dimensions), key=lambda g: _RANK[g])
    return ModelAttachGradingVerdict(
        grade=grade,
        dimensions=tuple(dimensions),
        gate=ModelContractAttachGateStatus(
            phase=EnumContractAttachGatePhase.ATTACHED, ready=True
        ),
    )

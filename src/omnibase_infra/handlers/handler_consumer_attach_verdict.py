# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler of node_consumer_attach_verdict_compute."""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_attach_grade import EnumAttachGrade
from omnibase_infra.enums.enum_attach_reading import EnumAttachReading
from omnibase_infra.enums.enum_reading_source import EnumReadingSource
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.models.health.model_attach_attempt import ModelAttachAttempt
from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.models.health.model_attach_grading_verdict import (
    ModelAttachGradingVerdict,
)
from omnibase_infra.models.health.model_attach_read_failure import (
    ModelAttachReadFailure,
)
from omnibase_infra.models.health.model_broker_group import ModelBrokerGroup
from omnibase_infra.models.health.model_consumer_attach_facts import (
    ModelConsumerAttachFacts,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_result import (
    ModelConsumerAttachVerdictComputeResult,
)
from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_malformed_entry import ModelMalformedEntry
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.runtime.enums.enum_contract_attach_gate_phase import (
    EnumContractAttachGatePhase,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)


class HandlerConsumerAttachVerdictCompute:
    """Handler of the node."""

    def handle(
        self,
        request: ModelConsumerAttachVerdictComputeRequest,
    ) -> ModelConsumerAttachVerdictComputeResult:
        grade_attach_readiness_value = grade_attach_readiness(
            contracts=request.contracts,
            exclusions=request.exclusions,
            attempts=request.attempts,
        )
        grade_consumer_sync_value = grade_consumer_sync(
            sync_reading=request.sync_reading,
            sync_groups=request.sync_groups,
            sync_failure=request.sync_failure,
            malformed=request.malformed,
        )
        grade_dispatch_deadline_value = grade_dispatch_deadline(
            deadline_reading=request.deadline_reading,
            deadline_status=request.deadline_status,
            deadline_failure=request.deadline_failure,
            malformed=request.malformed,
        )
        grade_consumer_attach_value = grade_consumer_attach(
            facts=ModelConsumerAttachFacts(
                broker_reading=request.broker_reading,
                broker_groups=request.broker_groups,
                broker_failure=request.broker_failure,
                broker_client_missing=request.broker_client_missing,
                live_reading=request.live_reading,
                live_groups=request.live_groups,
                live_failure=request.live_failure,
                expected_groups=request.expected_groups,
                projections=request.projections,
                idle_topics=request.idle_topics,
                awaiting_first_request=request.awaiting_first_request,
                malformed=request.malformed,
                grade_attach_readiness=grade_attach_readiness_value,
                grade_consumer_sync=grade_consumer_sync_value,
                grade_dispatch_deadline=grade_dispatch_deadline_value,
            )
        )
        return ModelConsumerAttachVerdictComputeResult(
            grade_consumer_attach=grade_consumer_attach_value,
        )

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    async def grade(
        self,
        request: ModelConsumerAttachVerdictComputeRequest,
    ) -> ModelAttachGradingVerdict:
        """The verdict of one request (ProtocolConsumerAttachVerdict)."""
        return self.handle(request).grade_consumer_attach


def grade_attach_readiness(
    contracts: tuple[ModelAttachContractFacts, ...],
    exclusions: tuple[ModelContractAttachExclusion, ...],
    attempts: tuple[ModelAttachAttempt, ...],
) -> ModelContractAttachGateStatus:
    def _is_command_topic(topic: str) -> bool:
        parts = topic.split(".")
        return len(parts) >= 5 and parts[0] == "onex" and (parts[1] == "cmd")

    required: set[str] = set()
    for contract in contracts:
        if (
            not contract.plugin_managed
            and contract.has_handler_routing
            and any(_is_command_topic(topic) for topic in contract.subscribe_topics)
        ):
            required.add(contract.name)
    winning: dict[str, ModelContractAttachResult] = {}
    for attempt in attempts:
        for result in attempt.results:
            winning[result.contract_name] = result
    exclusion_by_name: dict[str, ModelContractAttachExclusion] = {}
    for exclusion in exclusions:
        if exclusion.contract_name in required:
            exclusion_by_name[exclusion.contract_name] = exclusion
    excluded: dict[str, ModelContractAttachExclusion] = {}
    for name, exclusion in exclusion_by_name.items():
        winning_result: ModelContractAttachResult | None = winning.get(name)
        if (
            winning_result is None
            or winning_result.status == EnumContractAttachStatus.ATTACHED
        ):
            excluded[name] = exclusion
    required_contracts: list[str] = []
    attached_contracts: list[str] = []
    not_ready_contracts: list[str] = []
    failed_contracts: list[str] = []
    pending_contracts: list[str] = []
    for name in sorted(required):
        if name in excluded:
            continue
        required_contracts.append(name)
        current_result: ModelContractAttachResult | None = winning.get(name)
        if current_result is None:
            pending_contracts.append(name)
        elif current_result.status == EnumContractAttachStatus.ATTACHED:
            attached_contracts.append(name)
        elif current_result.status == EnumContractAttachStatus.NOT_READY:
            not_ready_contracts.append(name)
        elif current_result.status == EnumContractAttachStatus.FAILED:
            failed_contracts.append(name)
        else:
            pending_contracts.append(name)
    excluded_contracts = tuple(excluded[name] for name in sorted(excluded))
    if pending_contracts:
        phase = EnumContractAttachGatePhase.WIRING_IN_PROGRESS
    elif not_ready_contracts or failed_contracts:
        phase = EnumContractAttachGatePhase.BLOCKED
    else:
        phase = EnumContractAttachGatePhase.ATTACHED
    return ModelContractAttachGateStatus(
        phase=phase,
        ready=phase == EnumContractAttachGatePhase.ATTACHED,
        required_contracts=tuple(required_contracts),
        attached_contracts=tuple(attached_contracts),
        not_ready_contracts=tuple(not_ready_contracts),
        failed_contracts=tuple(failed_contracts),
        pending_contracts=tuple(pending_contracts),
        excluded_contracts=excluded_contracts,
    )


def grade_consumer_sync(
    sync_reading: EnumAttachReading,
    sync_groups: tuple[ModelConsumerSyncStatus, ...],
    sync_failure: ModelAttachReadFailure | None,
    malformed: tuple[ModelMalformedEntry, ...],
) -> ModelRuntimeHealthDimension:
    sync_malformed = tuple(
        entry for entry in malformed if entry.source == EnumReadingSource.SYNC
    )
    malformed_names = tuple(
        entry.identity if entry.identity else f"index {entry.index}"
        for entry in sync_malformed
    )
    malformed_suffix = ""
    if malformed_names:
        malformed_suffix = "; malformed sync entries: " + ", ".join(malformed_names)

    def _format_group(group: ModelConsumerSyncStatus) -> str:
        text = (
            f"{group.consumer_group} lag={group.backlog_records} "
            f"stalled={group.stalled_seconds:.0f}s of {group.unready_after_seconds:.0f}s window "
            f"last_advance={group.seconds_since_last_record:.0f}s reason={group.reason.value}"
        )
        if group.last_rejoin_failed:
            text += f" rejoin_failed(attempts={group.rejoin_count})"
        return text

    if sync_reading == EnumAttachReading.NOT_AVAILABLE:
        status = "DEGRADED" if sync_malformed else "HEALTHY"
        return ModelRuntimeHealthDimension(
            name="consumer_sync",
            status=status,
            detail="consumer-group sync reporting is not available on this transport"
            + malformed_suffix,
        )

    if sync_reading == EnumAttachReading.FAILED:
        error_text = sync_failure.error_text if sync_failure is not None else ""
        return ModelRuntimeHealthDimension(
            name="consumer_sync",
            status="DEGRADED",
            detail=f"consumer-group sync could not be read: {error_text}"
            + malformed_suffix,
        )

    if not sync_groups:
        status = "DEGRADED" if sync_malformed else "HEALTHY"
        return ModelRuntimeHealthDimension(
            name="consumer_sync",
            status=status,
            detail="no consumer groups attached yet" + malformed_suffix,
        )

    out_of_sync = tuple(group for group in sync_groups if not group.ready)
    held = tuple(group for group in sync_groups if group.stalled and group.ready)

    held_text = ""
    if held:
        held_text = (
            f"; {len(held)} group(s) carrying a stall held inside the window: "
            + "; ".join(_format_group(group) for group in held[:5])
        )

    if not out_of_sync:
        largest_lag = max(group.backlog_records for group in sync_groups)
        smallest_advance = min(group.seconds_since_last_record for group in sync_groups)
        detail = (
            (
                f"{len(sync_groups)} consumer group(s) in sync; max lag {largest_lag} record(s), "
                f"last advance {smallest_advance:.0f}s ago"
            )
            + held_text
            + malformed_suffix
        )
        status = "DEGRADED" if sync_malformed else "HEALTHY"
        return ModelRuntimeHealthDimension(
            name="consumer_sync", status=status, detail=detail
        )

    detail = (
        f"{len(out_of_sync)} of {len(sync_groups)} consumer group(s) out of sync: "
        + "; ".join(_format_group(group) for group in out_of_sync[:5])
    )
    if len(out_of_sync) > 5:
        detail += f"; +{len(out_of_sync) - 5} more"
    detail += held_text + malformed_suffix
    return ModelRuntimeHealthDimension(
        name="consumer_sync", status="CRITICAL", detail=detail
    )


def grade_dispatch_deadline(
    deadline_reading: EnumAttachReading,
    deadline_status: ModelDispatchDeadlineStatus | None,
    deadline_failure: ModelAttachReadFailure | None,
    malformed: tuple[ModelMalformedEntry, ...],
) -> ModelRuntimeHealthDimension:
    deadline_malformed = tuple(
        entry for entry in malformed if entry.source == EnumReadingSource.DEADLINE
    )

    def _malformed_name(entry: ModelMalformedEntry) -> str:
        return entry.identity if entry.identity else f"index {entry.index}"

    if deadline_reading == EnumAttachReading.NOT_AVAILABLE:
        return ModelRuntimeHealthDimension(
            name="dispatch_deadline",
            status="HEALTHY",
            detail="per-dispatch deadline reporting is not available on this transport",
        )
    if deadline_reading == EnumAttachReading.FAILED:
        error_text = (
            deadline_failure.error_text
            if deadline_failure is not None
            else "unknown error"
        )
        detail = f"abandoned dispatches could not be read: {error_text}"
        if deadline_malformed:
            detail += "; malformed deadline entries: " + ", ".join(
                _malformed_name(entry) for entry in deadline_malformed
            )
        return ModelRuntimeHealthDimension(
            name="dispatch_deadline", status="DEGRADED", detail=detail
        )
    if deadline_status is None:
        detail = "dispatch deadline status unavailable"
        if deadline_malformed:
            detail += ": " + ", ".join(
                _malformed_name(entry) for entry in deadline_malformed
            )
        return ModelRuntimeHealthDimension(
            name="dispatch_deadline", status="DEGRADED", detail=detail
        )
    record_status = getattr(deadline_status, "status", None)
    if record_status == "unhealthy":
        status = "CRITICAL"
    elif record_status == "degraded":
        status = "DEGRADED"
    elif record_status == "healthy":
        status = "HEALTHY"
    elif deadline_status.orphaned_dispatches > deadline_status.orphan_limit:
        status = "CRITICAL"
    elif (
        deadline_status.orphaned_dispatches > 0 or deadline_status.degrading_orphans > 0
    ):
        status = "DEGRADED"
    else:
        status = "HEALTHY"
    if deadline_malformed and status == "HEALTHY":
        status = "DEGRADED"
    detail = f"{deadline_status.orphaned_dispatches} abandoned dispatch(es) still running (limit {deadline_status.orphan_limit}, deadline {deadline_status.deadline_seconds:.0f}s, {deadline_status.deadline_expiries_total} expired since start)"
    if deadline_status.orphans:
        shown = list(deadline_status.orphans[:3])
        detail += ": " + "; ".join(shown)
        more = len(deadline_status.orphans) - 3
        if more > 0:
            detail += f"; +{more} more"
    if deadline_malformed:
        detail += "; malformed deadline entries: " + ", ".join(
            _malformed_name(entry) for entry in deadline_malformed
        )
    return ModelRuntimeHealthDimension(
        name="dispatch_deadline", status=status, detail=detail
    )


def grade_consumer_attach(facts: ModelConsumerAttachFacts) -> ModelAttachGradingVerdict:
    def _dim(name: str, status: str, detail: str) -> ModelRuntimeHealthDimension:
        return ModelRuntimeHealthDimension(name=name, status=status, detail=detail)

    def _malformed_name(entry: ModelMalformedEntry) -> str:
        if entry.identity:
            return entry.identity
        return f"index {entry.index}"

    dimensions: list[ModelRuntimeHealthDimension] = []
    if facts.broker_reading == EnumAttachReading.NOT_AVAILABLE:
        if facts.broker_client_missing:
            detail = "confluent-kafka not installed — consumer checks skipped"
        else:
            detail = "No bootstrap_servers configured — consumer checks skipped"
        dimensions.append(_dim("consumer_coverage", "HEALTHY", detail))
    elif facts.broker_reading == EnumAttachReading.FAILED:
        error_type = (
            facts.broker_failure.error_type if facts.broker_failure is not None else ""
        )
        dimensions.append(
            _dim("consumer_coverage", "DEGRADED", f"Admin client error: {error_type}")
        )
    else:
        filtered = [g for g in facts.broker_groups if g.group]
        listed = len(filtered)

        def _state(g: ModelBrokerGroup) -> str:
            return g.state.rsplit(".", 1)[-1].upper()

        empty_groups = [
            g for g in filtered if _state(g) in ("DEAD", "EMPTY", "UNKNOWN")
        ]
        empty_ids = {g.group for g in empty_groups}
        covering_ids = {
            g.group
            for g in filtered
            if _state(g) not in ("DEAD", "EMPTY", "UNKNOWN")
            and g.group not in empty_ids
        }
        if (
            facts.live_reading == EnumAttachReading.ANSWERED
            and len(facts.live_groups) >= 1
        ):
            expected = list(facts.live_groups)
            is_live = True
        else:
            expected = list(facts.expected_groups)
            is_live = False
        expected_ids = {e.effective_group for e in expected}
        if expected:
            empty_count = len(
                {g.group for g in empty_groups if g.group in expected_ids}
            )
        else:
            empty_count = len(empty_ids)
        if empty_count > 0:
            dimensions.append(
                _dim(
                    "empty_consumer_groups",
                    "DEGRADED",
                    f"{empty_count}/{listed} consumer groups are Empty",
                )
            )
        else:
            dimensions.append(
                _dim(
                    "empty_consumer_groups",
                    "HEALTHY",
                    f"All {listed} consumer groups active",
                )
            )
        awaiting_set_pre = set(facts.awaiting_first_request)
        idle_set_pre = set(facts.idle_topics)
        missing = [
            e
            for e in expected
            if e.effective_group not in covering_ids
            and e.contract not in awaiting_set_pre
            and (e.topic not in idle_set_pre)
        ]
        if not missing:
            dimensions.append(
                _dim(
                    "topic_coverage",
                    "HEALTHY",
                    f"All {len(expected)} expected consumer group(s) covered",
                )
            )
        else:
            if is_live:
                ordered_missing = list(missing)
            else:
                contract_order: list[str] = []
                for e in missing:
                    if e.contract not in contract_order:
                        contract_order.append(e.contract)
                ordered_missing = []
                for contract in contract_order:
                    for e in missing:
                        if e.contract == contract:
                            ordered_missing.append(e)
            items: list[str] = []
            for e in ordered_missing:
                name = e.base_group if is_live else e.contract
                items.append(f"{e.topic} ({name}: {e.effective_group})")
            shown = items[:5]
            text = ", ".join(shown)
            if len(items) > 5:
                text += f" … +{len(items) - 5} more"
            status = "CRITICAL" if len(missing) > 10 else "DEGRADED"
            dimensions.append(
                _dim(
                    "topic_coverage",
                    status,
                    f"{len(missing)} subscribe topic(s) have no active consumer group: {text}",
                )
            )
    idle_set = set(facts.idle_topics)
    remaining: list[ModelProjectionContractRef] = []
    for proj in facts.projections:
        if proj.subscribe_topics and all(t in idle_set for t in proj.subscribe_topics):
            continue
        remaining.append(proj)
    if facts.live_reading == EnumAttachReading.ANSWERED:
        attached_topics = {g.topic for g in facts.live_groups}
    else:
        attached_topics = set()
    live_malformed = [m for m in facts.malformed if m.source == EnumReadingSource.LIVE]
    live_error_type = (
        facts.live_failure.error_type if facts.live_failure is not None else ""
    )
    live_failed = (
        facts.live_reading == EnumAttachReading.FAILED
        and facts.live_failure is not None
    )

    def _force_degraded(detail: str) -> tuple[str, str]:
        extras: list[str] = []
        if live_failed:
            extras.append(f"{live_error_type}")
        for entry in live_malformed:
            extras.append(f"{_malformed_name(entry)}: {entry.detail}")
        if extras:
            return ("DEGRADED", detail + " (" + "; ".join(extras) + ")")
        return ("DEGRADED", detail)

    if not attached_topics:
        base_detail = "no live subscription registry available — projection attachment UNKNOWN (not asserted healthy)"
        if live_failed or live_malformed:
            status, detail = _force_degraded(base_detail)
        else:
            status, detail = ("HEALTHY", base_detail)
        dimensions.append(_dim("projection_attachment", status, detail))
    else:
        awaiting_set = set(facts.awaiting_first_request)
        unattached_names: list[str] = []
        dormant_names: list[str] = []
        for proj in remaining:
            if any(t not in attached_topics for t in proj.subscribe_topics):
                if proj.name in awaiting_set:
                    dormant_names.append(proj.name)
                else:
                    unattached_names.append(proj.name)
        unattached_names.sort()
        dormant_names.sort()

        def _format_names(names: list[str]) -> str:
            shown = names[:8]
            text = ", ".join(shown)
            if len(names) > 8:
                text += f", +{len(names) - 8} more"
            return text

        dormant_text = ""
        if dormant_names:
            dormant_text = f"; {len(dormant_names)} dormant by lazy start, attached on their first request (OMN-26316): {_format_names(dormant_names)}"
        total = len(remaining)
        if unattached_names:
            status = "DEGRADED"
            detail = f"{len(unattached_names)}/{total} declared projection(s) have no attached consumer and persist nothing: {_format_names(unattached_names)}{dormant_text}"
        else:
            status = "HEALTHY"
            if dormant_names:
                detail = f"{total - len(dormant_names)} of {total} declared projection(s) attached{dormant_text}"
            else:
                detail = f"All {total} declared projection(s) attached"
        if live_failed or live_malformed:
            status, detail = _force_degraded(detail)
        dimensions.append(_dim("projection_attachment", status, detail))
    dimensions.append(facts.grade_consumer_sync)
    dimensions.append(facts.grade_dispatch_deadline)
    rank = {"HEALTHY": 0, "DEGRADED": 1, "CRITICAL": 2}
    worst = "HEALTHY"
    for d in dimensions:
        if rank.get(d.status, 0) > rank.get(worst, 0):
            worst = d.status
    grade = EnumAttachGrade(worst)
    return ModelAttachGradingVerdict(
        grade=grade, dimensions=tuple(dimensions), gate=facts.grade_attach_readiness
    )


__all__ = ["HandlerConsumerAttachVerdictCompute"]

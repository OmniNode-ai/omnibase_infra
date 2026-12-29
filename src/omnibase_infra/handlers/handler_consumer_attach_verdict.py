# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler of node_consumer_attach_verdict_compute."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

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
from omnibase_infra.utils import apply_instance_discriminator
from omnibase_infra.utils.util_consumer_group import KAFKA_CONSUMER_GROUP_MAX_LENGTH

if TYPE_CHECKING:
    from omnibase_infra.runtime.auto_wiring.models import (
        ModelAutoWiringManifest,
        ModelDiscoveredContract,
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
                dimensions_before_coverage=request.dimensions_before_coverage,
                dimensions_after_attachment=request.dimensions_after_attachment,
                dimensions_after_deadline=request.dimensions_after_deadline,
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
    """Grade consumer attachment from facts already read; answer the dimensions, one grade, the counts and the name lists.

    No I/O, no clock, no environment. Return ModelAttachGradingVerdict with grade, dimensions, gate,
    consumer_group_count, empty_consumer_group_count, uncovered_topic_count, unattached_projections and
    dormant_projections. Every dimension built here is ModelRuntimeHealthDimension(name, status, detail) with
    status one of the texts HEALTHY, DEGRADED, CRITICAL. A malformed entry's name is its identity, or
    "index N" with its index when the identity is empty or None. gate is facts.grade_attach_readiness, unchanged.

    DIMENSIONS, in this order:
    1. every dimension of facts.dimensions_before_coverage, in its order, unchanged;
    2. the coverage dimensions: either consumer_coverage, or empty_consumer_groups then topic_coverage;
    3. projection_attachment;
    4. every dimension of facts.dimensions_after_attachment, in its order, unchanged;
    5. facts.grade_consumer_sync, then facts.grade_dispatch_deadline, unchanged;
    6. every dimension of facts.dimensions_after_deadline, in its order, unchanged.
    Return them as a tuple; this is the whole list, nothing else is added or dropped.

    grade is EnumAttachGrade of the worst status over every dimension of that returned tuple, the given ones
    included: CRITICAL over DEGRADED over HEALTHY; HEALTHY when none is worse.

    COVERAGE. By facts.broker_reading:
    - NOT_AVAILABLE: one dimension consumer_coverage HEALTHY, detail "confluent-kafka not installed — consumer
      checks skipped" when facts.broker_client_missing, else "No bootstrap_servers configured — consumer checks skipped".
    - FAILED: one dimension consumer_coverage DEGRADED, detail "Admin client error: {error_type}" from
      facts.broker_failure.
    - ANSWERED: the listed groups are facts.broker_groups with a non-empty group; listed is their number. A
      group's state is the text after its last dot, upper-cased; DEAD, EMPTY and UNKNOWN are empty. An id that
      is listed empty covers nothing, whatever else lists it; every other listed id covers.
      The expected groups are facts.live_groups when facts.live_reading is ANSWERED and it holds at least one
      (live mode), else facts.expected_groups.
      empty count: when there are expected groups, the number of distinct empty ids that are an effective_group of
      an expected group; else the number of distinct empty ids.
      Dimension empty_consumer_groups: DEGRADED "{empty}/{listed} consumer groups are Empty" when empty count
      is above 0, else HEALTHY "All {listed} consumer groups active".
      missing: each expected group e whose effective_group does not cover, and EITHER e.contract_known is False,
      OR (e.contract is not in facts.awaiting_first_request AND e.topic is not in facts.idle_topics). A group
      whose contract is not known is exempt by nothing: neither by an awaiting name nor by an idle topic.
      Dimension topic_coverage: with no missing group HEALTHY "All {count of expected groups} expected consumer
      group(s) covered". Else items "{topic} ({name}: {effective_group})", where name is e.base_group in live
      mode and e.contract otherwise. In live mode the order is that of the expected groups; otherwise the missing
      groups are grouped by contract, contracts in order of first appearance, each contract's groups in their
      own order. The first 5 items are joined by ", "; past 5 append " … +{n} more". status CRITICAL when more
      than 10 are missing, else DEGRADED. detail "{number missing} subscribe topic(s) have no active consumer
      group: {items}".

    COUNTS. consumer_group_count is listed, empty_consumer_group_count the empty count and uncovered_topic_count
    the number of missing groups when facts.broker_reading is ANSWERED; all three are 0 otherwise.

    PROJECTION ATTACHMENT. attached topics: the topics of facts.live_groups when facts.live_reading is ANSWERED,
    else none. A projection of facts.projections is left out when it has subscribe topics and all of them are in
    facts.idle_topics; total is the number of the others.
    The live read FAILED when facts.live_reading is FAILED and facts.live_failure is given. The live entries are
    the facts.malformed entries of source LIVE. When the read failed or there are live entries, the dimension is
    "forced": its status is DEGRADED whatever it was, and its detail gets " (" + parts joined by "; " + ")" at
    the end, the parts being the failure's error_type when the read failed, then "{name}: {entry.detail}" for each
    live entry.
    - With no attached topics: HEALTHY "no live subscription registry available — projection attachment UNKNOWN
      (not asserted healthy)", forced when it applies. unattached_projections and dormant_projections are ().
    - Else: among the projections that are not left out, one with any subscribe topic not attached is dormant when
      its name is in facts.awaiting_first_request, else unattached. Sort each list of names. unattached_projections
      and dormant_projections are these two whole sorted lists as tuples, never cut.
      A names text is the first 8 names joined by ", ", then ", +{n} more" past 8. The dormant text is empty with no
      dormant name, else "; {number dormant} dormant by lazy start, attached on their first request (OMN-26316):
      {names text of dormant}".
      With an unattached name: DEGRADED "{number unattached}/{total} declared projection(s) have no attached consumer
      and persist nothing: {names text of unattached}{dormant text}".
      Else HEALTHY: with dormant names "{total minus number dormant} of {total} declared projection(s)
      attached{dormant text}", without "All {total} declared projection(s) attached".
      Forced when it applies.
    The dimension is named projection_attachment.
    """
    coverage: list[ModelRuntimeHealthDimension] = []
    consumer_group_count = 0
    empty_consumer_group_count = 0
    uncovered_topic_count = 0

    if facts.broker_reading == EnumAttachReading.NOT_AVAILABLE:
        detail = (
            "confluent-kafka not installed — consumer checks skipped"
            if facts.broker_client_missing
            else "No bootstrap_servers configured — consumer checks skipped"
        )
        coverage.append(
            ModelRuntimeHealthDimension(
                name="consumer_coverage", status="HEALTHY", detail=detail
            )
        )
    elif facts.broker_reading == EnumAttachReading.FAILED:
        error_type = (
            facts.broker_failure.error_type if facts.broker_failure is not None else ""
        )
        coverage.append(
            ModelRuntimeHealthDimension(
                name="consumer_coverage",
                status="DEGRADED",
                detail=f"Admin client error: {error_type}",
            )
        )
    else:  # ANSWERED
        listed_groups = [g for g in facts.broker_groups if g.group]
        listed = len(listed_groups)
        consumer_group_count = listed
        empty_ids: set[str] = set()
        for g in listed_groups:
            state = g.state.rsplit(".", 1)[-1].upper()
            if state in {"DEAD", "EMPTY", "UNKNOWN"}:
                empty_ids.add(g.group)
        covering = {g.group for g in listed_groups} - empty_ids

        live_mode = (
            facts.live_reading == EnumAttachReading.ANSWERED
            and len(facts.live_groups) >= 1
        )
        expected = facts.live_groups if live_mode else facts.expected_groups

        if expected:
            empty_consumer_group_count = len(
                {e.effective_group for e in expected if e.effective_group in empty_ids}
            )
        else:
            empty_consumer_group_count = len(empty_ids)

        if empty_consumer_group_count > 0:
            coverage.append(
                ModelRuntimeHealthDimension(
                    name="empty_consumer_groups",
                    status="DEGRADED",
                    detail=f"{empty_consumer_group_count}/{listed} consumer groups are Empty",
                )
            )
        else:
            coverage.append(
                ModelRuntimeHealthDimension(
                    name="empty_consumer_groups",
                    status="HEALTHY",
                    detail=f"All {listed} consumer groups active",
                )
            )

        awaiting = set(facts.awaiting_first_request)
        idle = set(facts.idle_topics)
        missing: list = []
        for e in expected:
            if e.effective_group in covering:
                continue
            if not e.contract_known or (
                e.contract not in awaiting and e.topic not in idle
            ):
                missing.append(e)
        uncovered_topic_count = len(missing)

        if not missing:
            coverage.append(
                ModelRuntimeHealthDimension(
                    name="topic_coverage",
                    status="HEALTHY",
                    detail=f"All {len(expected)} expected consumer group(s) covered",
                )
            )
        else:
            if live_mode:
                ordered_missing = list(missing)
            else:
                ordered_missing = []
                seen_contracts: list[str] = []
                for e in missing:
                    if e.contract not in seen_contracts:
                        seen_contracts.append(e.contract)
                for contract in seen_contracts:
                    ordered_missing.extend(e for e in missing if e.contract == contract)
            items = []
            for e in ordered_missing:
                name = e.base_group if live_mode else e.contract
                items.append(f"{e.topic} ({name}: {e.effective_group})")
            shown = items[:5]
            items_text = ", ".join(shown)
            if len(items) > 5:
                items_text += f" … +{len(items) - 5} more"
            coverage.append(
                ModelRuntimeHealthDimension(
                    name="topic_coverage",
                    status="CRITICAL" if len(missing) > 10 else "DEGRADED",
                    detail=f"{len(missing)} subscribe topic(s) have no active consumer group: {items_text}",
                )
            )

    # Projection attachment
    attached_topics = (
        {g.topic for g in facts.live_groups}
        if facts.live_reading == EnumAttachReading.ANSWERED
        else set()
    )
    idle_set = set(facts.idle_topics)
    awaiting_set = set(facts.awaiting_first_request)
    active_projections = [
        p
        for p in facts.projections
        if not (p.subscribe_topics and all(t in idle_set for t in p.subscribe_topics))
    ]
    total = len(active_projections)

    live_failed = (
        facts.live_reading == EnumAttachReading.FAILED
        and facts.live_failure is not None
    )
    live_entries = [m for m in facts.malformed if m.source == EnumReadingSource.LIVE]
    forced = live_failed or bool(live_entries)
    forced_parts: list[str] = []
    if live_failed and facts.live_failure is not None:
        forced_parts.append(facts.live_failure.error_type)
    for entry in live_entries:
        entry_name = entry.identity if entry.identity else f"index {entry.index}"
        forced_parts.append(f"{entry_name}: {entry.detail}")

    def apply_forced(status: str, detail: str) -> ModelRuntimeHealthDimension:
        if forced:
            status = "DEGRADED"
            detail = detail + " (" + "; ".join(forced_parts) + ")"
        return ModelRuntimeHealthDimension(
            name="projection_attachment", status=status, detail=detail
        )

    def names_text(names: list[str]) -> str:
        if len(names) <= 8:
            return ", ".join(names)
        return ", ".join(names[:8]) + f", +{len(names) - 8} more"

    if not attached_topics:
        projection_dim = apply_forced(
            "HEALTHY",
            "no live subscription registry available — projection attachment UNKNOWN (not asserted healthy)",
        )
        unattached_projections: tuple[str, ...] = ()
        dormant_projections: tuple[str, ...] = ()
    else:
        unattached: list[str] = []
        dormant: list[str] = []
        for p in active_projections:
            if any(t not in attached_topics for t in p.subscribe_topics):
                if p.name in awaiting_set:
                    dormant.append(p.name)
                else:
                    unattached.append(p.name)
        unattached.sort()
        dormant.sort()
        unattached_projections = tuple(unattached)
        dormant_projections = tuple(dormant)
        dormant_text = ""
        if dormant:
            dormant_text = (
                f"; {len(dormant)} dormant by lazy start, attached on their first request "
                f"(OMN-26316): {names_text(dormant)}"
            )
        if unattached:
            projection_dim = apply_forced(
                "DEGRADED",
                f"{len(unattached)}/{total} declared projection(s) have no attached consumer "
                f"and persist nothing: {names_text(unattached)}{dormant_text}",
            )
        else:
            if dormant:
                detail = f"{total - len(dormant)} of {total} declared projection(s) attached{dormant_text}"
            else:
                detail = f"All {total} declared projection(s) attached"
            projection_dim = apply_forced("HEALTHY", detail)

    dimensions: tuple[ModelRuntimeHealthDimension, ...] = (
        tuple(facts.dimensions_before_coverage)
        + tuple(coverage)
        + (projection_dim,)
        + tuple(facts.dimensions_after_attachment)
        + (facts.grade_consumer_sync, facts.grade_dispatch_deadline)
        + tuple(facts.dimensions_after_deadline)
    )

    grade = EnumAttachGrade.HEALTHY
    for dim in dimensions:
        if dim.status == "CRITICAL":
            grade = EnumAttachGrade.CRITICAL
            break
        if dim.status == "DEGRADED":
            grade = EnumAttachGrade.DEGRADED

    return ModelAttachGradingVerdict(
        grade=grade,
        dimensions=dimensions,
        gate=facts.grade_attach_readiness,
        consumer_group_count=consumer_group_count,
        empty_consumer_group_count=empty_consumer_group_count,
        uncovered_topic_count=uncovered_topic_count,
        unattached_projections=unattached_projections,
        dormant_projections=dormant_projections,
    )


def attach_contract_facts_of(
    contract: ModelDiscoveredContract,
) -> ModelAttachContractFacts:
    """The facts of one contract, as it is declared."""
    return ModelAttachContractFacts(
        name=contract.name,
        subscribe_topics=contract.event_bus.subscribe_topics
        if contract.event_bus
        else (),
        plugin_managed=bool(contract.event_bus and contract.event_bus.plugin_managed),
        has_handler_routing=contract.handler_routing is not None,
    )


def attach_contract_facts(
    manifest: ModelAutoWiringManifest,
) -> tuple[ModelAttachContractFacts, ...]:
    """The facts of every contract of ``manifest``, in its order, none left out."""
    return tuple(attach_contract_facts_of(contract) for contract in manifest.contracts)


def contract_is_required(contract: ModelDiscoveredContract) -> bool:
    """Whether readiness requires ``contract``, as ``grade_attach_readiness`` rules.

    It does when the boot interleave attaches it (handler routing, not managed
    by a plugin) and it subscribes a command topic.
    """
    facts = attach_contract_facts_of(contract)
    return bool(grade_attach_readiness((facts,), (), ()).required_contracts)


def format_attach_summary(status: ModelContractAttachGateStatus) -> str:
    """One line naming how many contracts attached and which are not.

    Emitted on every transition and on every ``/ready`` scrape of a blocked
    lane, so the blocking contract names are readable without parsing JSON.
    """
    attached = len(status.attached_contracts)
    required = len(status.required_contracts)
    parts = [f"{attached}/{required} contracts attached"]
    for label, names in (
        ("failed", status.failed_contracts),
        ("not_ready", status.not_ready_contracts),
        ("pending", status.pending_contracts),
    ):
        if names:
            parts.append(f"{label}=[{', '.join(names)}]")
    return ", ".join([*parts, *filter(None, [status.failure])])


def limit_group_id(
    instance_discriminated_id: str, topic_suffix: str, hash_input: str
) -> str:
    """The group id with its topic suffix, held to Kafka's 255-character limit."""
    effective_group_id = f"{instance_discriminated_id}{topic_suffix}"

    # Enforce Kafka's 255-char group_id limit on the *final* ID (after
    # both instance discriminator and topic suffix have been applied).
    # apply_instance_discriminator() enforces the limit on its own output,
    # but the topic suffix added above can push the total over the max.
    #
    # Truncation strategy: preserve the topic suffix for debuggability.
    #
    # The group ID has the structure: {prefix}{topic_suffix} where the
    # prefix is the instance-discriminated base ID and topic_suffix is
    # ".__t.{topic}".  Naive truncation from the right destroys the
    # topic suffix, making it impossible to tell which topic a consumer
    # group belongs to when inspecting Kafka admin tools.
    #
    # Instead, we:
    #   1. Extract the topic suffix (.__t.{topic})
    #   2. Compute available space for the prefix: max - len(suffix) - 1 - 8
    #      (1 for underscore separator, 8 for hash)
    #   3. Truncate the prefix, append _<hash>, then re-append the suffix
    #   4. If even the suffix + hash alone exceed max length, fall back to
    #      a full hash truncation without suffix preservation
    # Truncation logic is tested in TestKafkaEventBusInstanceDiscriminator:
    #   test_effective_group_id_enforces_max_length (basic case)
    #   test_truncation_with_very_long_topic_name (suffix near limit)
    #   test_truncation_hash_fallback_path (suffix exceeds limit)
    #   test_truncation_preserves_topic_suffix_when_possible
    if len(effective_group_id) > KAFKA_CONSUMER_GROUP_MAX_LENGTH:
        hash_suffix = hashlib.sha256(hash_input.encode()).hexdigest()[:8]

        # Try to preserve topic suffix for debuggability
        # hash_overhead = 1 (underscore) + 8 (hash hex chars) = 9
        hash_overhead = 9
        available_for_prefix = (
            KAFKA_CONSUMER_GROUP_MAX_LENGTH - len(topic_suffix) - hash_overhead
        )

        if available_for_prefix > 0:
            # Suffix-preserving truncation: {truncated_prefix}_{hash}{topic_suffix}
            truncated_prefix = instance_discriminated_id[:available_for_prefix]
            effective_group_id = f"{truncated_prefix}_{hash_suffix}{topic_suffix}"
        else:
            # Topic suffix + hash alone exceed max length; fall back to
            # plain prefix truncation without suffix preservation.
            max_prefix_length = KAFKA_CONSUMER_GROUP_MAX_LENGTH - hash_overhead
            effective_group_id = (
                f"{effective_group_id[:max_prefix_length]}_{hash_suffix}"
            )
    return effective_group_id


def effective_topic_group_id(
    base_group_id: str, topic: str, instance_id: str | None
) -> str:
    """The id a bus of ``instance_id`` subscribes ``base_group_id`` on ``topic`` with."""
    return limit_group_id(
        apply_instance_discriminator(base_group_id, instance_id),
        f".__t.{topic}",
        f"{base_group_id}|{instance_id or ''}|{topic}",
    )


__all__ = ["HandlerConsumerAttachVerdictCompute"]

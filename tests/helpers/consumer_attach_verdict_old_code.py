# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The old grading behind the request and verdict records (OMN-28647).

``grade_with_old_code`` drives one real ``ServiceRuntimeHealthMonitor`` cycle
and the real ``ContractAttachReadinessGate``. Only the sources they read (the
bus, the broker listing, discovery, the idle watches) are stood in for.
"""

from __future__ import annotations

from typing import cast
from unittest.mock import patch

from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.protocols.protocol_event_bus_like import ProtocolEventBusLike
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
    derive_required_contract_names,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    ConsumerGroupSnapshot,
    ServiceRuntimeHealthMonitor,
)
from tests.helpers.consumer_attach_verdict_checks import (
    EnumAttachGrade,
    EnumAttachReading,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
)
from tests.unit.runtime.health.test_contract_attach_readiness_gate_omn17372 import (
    _contract,
)
from tests.unit.services.test_runtime_health_consumer_sync_dimension_omn18640 import (
    _manifest as _empty_manifest,
)

_MONITOR = "omnibase_infra.services.service_runtime_health_monitor"
_BROKER_DIMENSIONS = (
    "consumer_coverage",
    "empty_consumer_groups",
    "topic_coverage",
)


class _Bus:
    """A bus that answers, or fails, exactly as the request says."""

    def __init__(self, request: ModelAttachGradingRequest) -> None:
        self._request = request
        if request.sync_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.consumer_sync_statuses = self._sync
        if request.deadline_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.dispatch_deadline_status = self._deadline

    async def publish_envelope(self, envelope: object, topic: str) -> None:
        """The monitor's own event goes nowhere."""

    def get_consumer_groups(self) -> dict[tuple[str, str], str]:
        return {
            (g.topic, g.group_id): g.group_id for g in self._request.expected_groups
        }

    def _sync(self) -> tuple[ModelConsumerSyncStatus, ...]:
        if self._request.sync_reading is EnumAttachReading.FAILED:
            raise RuntimeError("sync read failed")
        return self._request.sync_groups

    def _deadline(self) -> ModelDispatchDeadlineStatus:
        if self._request.deadline_reading is EnumAttachReading.FAILED:
            raise RuntimeError("deadline read failed")
        status = self._request.deadline_status
        if status is None:
            status = ModelDispatchDeadlineStatus(
                deadline_seconds=600.0,
                orphan_limit=3,
                orphaned_dispatches=0,
                degrading_orphans=0,
                deadline_expiries_total=0,
                oldest_orphan_age_seconds=0.0,
                orphans=(),
            )
        return status


async def _run_monitor(
    request: ModelAttachGradingRequest,
) -> ModelRuntimeHealthCheckEvent:
    def list_groups(
        bootstrap_servers: str, request_timeout_ms: int
    ) -> list[ConsumerGroupSnapshot]:
        if request.broker_reading is EnumAttachReading.FAILED:
            raise RuntimeError("broker read failed")
        return [
            ConsumerGroupSnapshot(group_id=g.group_id, state=g.state)
            for g in request.broker_groups
        ]

    broker = (
        ""
        if request.broker_reading is EnumAttachReading.NOT_AVAILABLE
        else "broker.invalid:9092"
    )
    monitor = ServiceRuntimeHealthMonitor(
        event_bus=cast("ProtocolEventBusLike", _Bus(request)),
        bootstrap_servers=broker,
        check_interval_seconds=300.0,
        boot_grace_seconds=0.0,
    )
    with (
        patch(f"{_MONITOR}._discover_contracts", return_value=_empty_manifest()),
        patch(
            f"{_MONITOR}._filter_manifest_for_runtime_profile",
            side_effect=lambda manifest: manifest,
        ),
        patch(f"{_MONITOR}._list_consumer_group_snapshots", list_groups),
        patch(
            f"{_MONITOR}.select_projection_contracts",
            return_value=request.projections,
        ),
        patch(
            f"{_MONITOR}.idle_watched_topics",
            return_value=frozenset(request.idle_topics),
        ),
        patch(
            f"{_MONITOR}.deferral.awaiting_first_request",
            return_value=frozenset(request.awaiting_first_request),
        ),
    ):
        return await monitor.run_once()


async def grade_with_old_code(
    request: ModelAttachGradingRequest,
) -> ModelAttachGradingVerdict:
    """Grade ``request`` with the monitor and the gate as they are."""
    event = await _run_monitor(request)
    dimensions = {d.name: d for d in event.dimensions}
    broker = [dimensions[n] for n in _BROKER_DIMENSIONS if n in dimensions]
    broker_grades = {d.status for d in broker}
    broker_grade = next(
        (g for g in ("CRITICAL", "DEGRADED") if g in broker_grades), "HEALTHY"
    )

    manifest = ModelAutoWiringManifest(
        contracts=tuple(
            _contract(
                c.name,
                c.subscribe_topics,
                plugin_managed=c.plugin_managed,
                **({} if c.has_handler_routing else {"handler_routing": None}),
            )
            for c in request.contracts
        )
    )
    gate = ContractAttachReadinessGate(derive_required_contract_names(manifest))
    gate.exclude(request.exclusions)
    for one_attempt in request.attempts:
        gate.record(one_attempt.results)

    return ModelAttachGradingVerdict(
        grade=EnumAttachGrade(event.status),
        sync_grade=EnumAttachGrade(dimensions["consumer_sync"].status),
        sync_detail=dimensions["consumer_sync"].detail,
        deadline_grade=EnumAttachGrade(dimensions["dispatch_deadline"].status),
        deadline_detail=dimensions["dispatch_deadline"].detail,
        broker_grade=EnumAttachGrade(broker_grade),
        broker_detail="; ".join(d.detail for d in broker),
        projection_grade=EnumAttachGrade(dimensions["projection_attachment"].status),
        projection_detail=dimensions["projection_attachment"].detail,
        gate=gate.status(),
    )

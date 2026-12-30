# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime's own callers behind the request and verdict records (OMN-28647).

``grade_with_old_code`` keeps its name from the time the callers graded by
themselves; since OMN-28648 they ask the node. It drives one real ``ServiceRuntimeHealthMonitor`` cycle,
and the real ``ContractAttachReadinessGate`` through the kernel's own
``record_attach_gate``. Only the sources they read (the bus, the broker listing,
discovery, the idle watches) are stood in for: the expected groups are derived
by the monitor from a discovered manifest, and the live ones are read by it from
the bus registry. Only the dimensions the grading owns are answered; the
monitor's other dimensions stay with its own caller.
"""

from __future__ import annotations

import builtins
from typing import cast
from unittest.mock import patch

from omnibase_infra.handlers.boot_readiness_checks import record_attach_gate
from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.protocols.protocol_event_bus_like import ProtocolEventBusLike
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    ConsumerGroupSnapshot,
    ServiceRuntimeHealthMonitor,
    _expected_consumer_groups_from_manifest,
)
from tests.helpers.consumer_attach_caller_args import gate_for_manifest
from tests.helpers.consumer_attach_verdict_checks import (
    GROUP_ENV,
    GROUP_INSTANCE,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachGrade,
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachGradingVerdict,
    ModelAttachReadFailure,
)
from tests.unit.runtime.health.test_contract_attach_readiness_gate_omn17372 import (
    _contract,
)

_MONITOR = "omnibase_infra.services.service_runtime_health_monitor"
_SEVERITY = ("HEALTHY", "DEGRADED", "CRITICAL")
_OWNED_DIMENSIONS = (
    "consumer_coverage",
    "empty_consumer_groups",
    "topic_coverage",
    "projection_attachment",
    "consumer_sync",
    "dispatch_deadline",
)


def _raised(failure: ModelAttachReadFailure | None) -> Exception:
    """The exception a failed source raises, with its own type name and text."""
    assert failure is not None
    kind = getattr(builtins, failure.error_type, None)
    if not (isinstance(kind, type) and issubclass(kind, Exception)):
        kind = type(failure.error_type, (Exception,), {})
    return cast("Exception", kind(failure.error_text))


class _Bus:
    """A bus that answers, or fails, exactly as the request says.

    A source that is not available is a method the bus does not have, which is
    how the monitor finds that out.
    """

    def __init__(self, request: ModelAttachGradingRequest) -> None:
        self._request = request
        if request.sync_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.consumer_sync_statuses = self._sync
        if request.deadline_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.dispatch_deadline_status = self._deadline
        if request.live_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.get_consumer_groups = self._live

    async def publish_envelope(self, envelope: object, topic: str) -> None:
        """The monitor's own event goes nowhere."""

    def _malformed(self, source: EnumReadingSource) -> list[tuple[int, str]]:
        return sorted(
            (m.index, m.detail) for m in self._request.malformed if m.source is source
        )

    def _live(self) -> dict[object, str]:
        if self._request.live_reading is EnumAttachReading.FAILED:
            raise _raised(self._request.live_failure)
        groups: dict[object, str] = {
            (g.topic, g.base_group_id): g.effective_group_id
            for g in self._request.live_groups
        }
        for index, _detail in self._malformed(EnumReadingSource.LIVE):
            groups[f"malformed-{index}"] = ""
        return groups

    def _sync(self) -> tuple[ModelConsumerSyncStatus, ...]:
        if self._request.sync_reading is EnumAttachReading.FAILED:
            raise _raised(self._request.sync_failure)
        entries: list[object] = list(self._request.sync_groups)
        for index, detail in self._malformed(EnumReadingSource.SYNC):
            entries.insert(index, detail)
        return cast("tuple[ModelConsumerSyncStatus, ...]", tuple(entries))

    def _deadline(self) -> ModelDispatchDeadlineStatus | None:
        if self._request.deadline_reading is EnumAttachReading.FAILED:
            raise _raised(self._request.deadline_failure)
        return self._request.deadline_status


def _discovered_manifest(
    request: ModelAttachGradingRequest,
) -> ModelAutoWiringManifest:
    """The manifest the monitor derives the expected groups from."""
    topics: dict[str, list[str]] = {}
    for group in request.expected_groups:
        topics.setdefault(group.contract_name, []).append(group.topic)
    manifest = ModelAutoWiringManifest(
        contracts=tuple(
            _contract(name, tuple(subscribed)) for name, subscribed in topics.items()
        )
    )
    derived = {
        (g.topic, g.effective_group)
        for g in _expected_consumer_groups_from_manifest(
            manifest, environment=GROUP_ENV, instance_id=GROUP_INSTANCE
        )
    }
    requested = {(g.topic, g.effective_group_id) for g in request.expected_groups}
    if derived != requested:
        raise ValueError(
            f"expected groups {requested} are not the ones the runtime derives {derived}"
        )
    return manifest


async def _run_monitor(
    request: ModelAttachGradingRequest,
) -> ModelRuntimeHealthCheckEvent:
    def list_groups(
        bootstrap_servers: str, request_timeout_ms: int
    ) -> list[ConsumerGroupSnapshot]:
        if request.broker_client_missing:
            raise ImportError("confluent_kafka")
        if request.broker_reading is EnumAttachReading.FAILED:
            raise _raised(request.broker_failure)
        return [
            ConsumerGroupSnapshot(group_id=g.group_id, state=g.state)
            for g in request.broker_groups
        ]

    addressed = (
        request.broker_reading is not EnumAttachReading.NOT_AVAILABLE
        or request.broker_client_missing
    )
    monitor = ServiceRuntimeHealthMonitor(
        event_bus=cast("ProtocolEventBusLike", _Bus(request)),
        bootstrap_servers="broker.invalid:9092" if addressed else "",
        check_interval_seconds=300.0,
        boot_grace_seconds=0.0,
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
        environment=GROUP_ENV,
        instance_id=GROUP_INSTANCE,
    )
    with (
        patch(
            f"{_MONITOR}._discover_contracts",
            return_value=_discovered_manifest(request),
        ),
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
    owned = tuple(d for d in event.dimensions if d.name in _OWNED_DIMENSIONS)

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
    gate = gate_for_manifest(manifest)
    first = request.attempts[0].results if request.attempts else ()
    record_attach_gate(gate, first, request.exclusions, "attach-verdict-check")
    for later in request.attempts[1:]:
        gate.record(later.results)

    return ModelAttachGradingVerdict(
        grade=EnumAttachGrade(
            max((d.status for d in owned), key=_SEVERITY.index, default=_SEVERITY[0])
        ),
        dimensions=owned,
        gate=gate.status(),
    )

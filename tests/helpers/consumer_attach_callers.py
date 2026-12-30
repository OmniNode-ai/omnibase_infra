# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Drives the two callers of the consumer attach verdict (OMN-28648).

One real ``ServiceRuntimeHealthMonitor.run_once`` with only its readings stood
in for: discovery, the broker listing, the bus, the projections, the idle and
awaiting sets and the process-wide counters. The builder of the callers hands
the monitor and the gate these keyword arguments:

``ServiceRuntimeHealthMonitor(..., attach_verdict=, environment=, instance_id=)``
``ContractAttachReadinessGate(contracts, attach_verdict=)``

where ``contracts`` are ``ModelAttachContractFacts`` of the manifest.
"""

from __future__ import annotations

import builtins
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from omnibase_infra.enums.enum_consumer_group_purpose import EnumConsumerGroupPurpose
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_ref import (
    ModelHandlerRef,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
    ModelHandlerRouting,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing_entry import (
    ModelHandlerRoutingEntry,
)
from omnibase_infra.runtime.observability.consumer_flow_counters import (
    ConsumerFlowCounters,
)
from omnibase_infra.runtime.observability.projection_apply_counters import (
    ProjectionApplyCounters,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    ConsumerGroupSnapshot,
    ServiceRuntimeHealthMonitor,
)
from omnibase_infra.utils import compute_consumer_group_id
from tests.helpers.consumer_attach_verdict_checks import (
    GROUP_ENV,
    GROUP_INSTANCE,
    GROUP_VERSION,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachReading,
    EnumReadingSource,
    ModelAttachGradingRequest,
    ModelAttachReadFailure,
)

MONITOR = "omnibase_infra.services.service_runtime_health_monitor"
FIXTURES = Path(__file__).parents[1] / "unit/runtime/fixtures/consumer_attach_callers"


def raised(failure: ModelAttachReadFailure | None) -> Exception:
    """The exception a failed source raises, with its own type name and text."""
    assert failure is not None
    kind = getattr(builtins, failure.error_type, None)
    if not (isinstance(kind, type) and issubclass(kind, Exception)):
        kind = type(failure.error_type, (Exception,), {})
    return cast("Exception", kind(failure.error_text))


class ScenarioBus:
    """A bus that answers, or fails, as the scenario says, and keeps what it is sent.

    A source that is not available is a method the bus does not have, which is
    how the monitor finds that out.
    """

    def __init__(self, request: ModelAttachGradingRequest) -> None:
        self.request = request
        self.emitted: list[ModelRuntimeHealthCheckEvent] = []
        if request.sync_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.consumer_sync_statuses = self._sync
        if request.deadline_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.dispatch_deadline_status = self._deadline
        if request.live_reading is not EnumAttachReading.NOT_AVAILABLE:
            self.get_consumer_groups = self._live

    async def publish_envelope(self, envelope: Any, topic: str) -> None:
        self.emitted.append(envelope.payload)

    def _malformed(self, source: EnumReadingSource) -> list[tuple[int, str]]:
        return sorted(
            (m.index, m.detail) for m in self.request.malformed if m.source is source
        )

    def _live(self) -> dict[object, str]:
        if self.request.live_reading is EnumAttachReading.FAILED:
            raise raised(self.request.live_failure)
        groups: dict[object, str] = {
            (g.topic, g.base_group_id): g.effective_group_id
            for g in self.request.live_groups
        }
        for index, _detail in self._malformed(EnumReadingSource.LIVE):
            groups[f"malformed-{index}"] = ""
        return groups

    def _sync(self) -> tuple[Any, ...]:
        if self.request.sync_reading is EnumAttachReading.FAILED:
            raise raised(self.request.sync_failure)
        entries: list[object] = list(self.request.sync_groups)
        for index, detail in self._malformed(EnumReadingSource.SYNC):
            entries.insert(index, detail)
        return tuple(entries)

    def _deadline(self) -> Any:
        if self.request.deadline_reading is EnumAttachReading.FAILED:
            raise raised(self.request.deadline_failure)
        return self.request.deadline_status


_DEFAULT_ROUTING: ModelHandlerRouting = ModelHandlerRouting(
    routing_strategy="payload_type_match",
    handlers=(
        ModelHandlerRoutingEntry(
            handler=ModelHandlerRef(name="StubHandler", module="tests.stub"),
            event_model=ModelHandlerRef(name="ModelStub", module="tests.stub"),
            operation=None,
        ),
    ),
)


def _contract(name: str, topics: tuple[str, ...]) -> ModelDiscoveredContract:
    """A contract shaped like one the boot interleave will actually attach."""
    return ModelDiscoveredContract(
        name=name,
        node_type="EFFECT_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=Path("/nonexistent") / name / "contract.yaml",
        entry_point_name=name,
        package_name="omnibase_infra",
        event_bus=ModelEventBusWiring(subscribe_topics=topics),
        handler_routing=_DEFAULT_ROUTING,
    )


def manifest_of(
    topics_by_contract: dict[str, tuple[str, ...]],
) -> ModelAutoWiringManifest:
    """A discovered manifest of command contracts with these subscribe topics."""
    return ModelAutoWiringManifest(
        contracts=tuple(
            _contract(name, topics) for name, topics in topics_by_contract.items()
        )
    )


def topics_of(request: ModelAttachGradingRequest) -> dict[str, tuple[str, ...]]:
    """The contracts and topics whose expected groups the request names."""
    topics: dict[str, list[str]] = {}
    for group in request.expected_groups:
        topics.setdefault(group.contract_name, []).append(group.topic)
    return {name: tuple(subscribed) for name, subscribed in topics.items()}


def base_group_of(name: str, *, environment: str = GROUP_ENV) -> str:
    """The base group id the runtime computes for a manifest contract."""
    return compute_consumer_group_id(
        ModelNodeIdentity(
            env=environment,
            service="omnibase_infra",
            node_name=name,
            version=GROUP_VERSION,
        ),
        EnumConsumerGroupPurpose.CONSUME,
    )


@dataclass
class Scenario:
    """One cycle's readings; ``request`` holds what the shared records can say."""

    request: ModelAttachGradingRequest
    manifest: ModelAutoWiringManifest | None = None
    snapshots: list[ConsumerGroupSnapshot] | None = None
    discovery_raises: Exception | None = None
    nonwriting: frozenset[str] = field(default_factory=frozenset)

    def discovered(self) -> ModelAutoWiringManifest:
        if self.discovery_raises is not None:
            raise self.discovery_raises
        if self.manifest is not None:
            return self.manifest
        return manifest_of(topics_of(self.request))

    def listed(
        self, bootstrap_servers: str, request_timeout_ms: int
    ) -> list[ConsumerGroupSnapshot]:
        request = self.request
        if request.broker_client_missing:
            raise ImportError("confluent_kafka")
        if request.broker_reading is EnumAttachReading.FAILED:
            raise raised(request.broker_failure)
        if self.snapshots is not None:
            return self.snapshots
        return [
            ConsumerGroupSnapshot(group_id=g.group_id, state=g.state)
            for g in request.broker_groups
        ]

    @property
    def addressed(self) -> str:
        request = self.request
        given = (
            request.broker_reading is not EnumAttachReading.NOT_AVAILABLE
            or request.broker_client_missing
        )
        return "broker.invalid:9092" if given else ""


@contextmanager
def stubbed_readings(
    scenario: Scenario, *, environment: dict[str, str] | None = None
) -> Iterator[None]:
    """Stand in for every reading the monitor takes during one cycle."""
    request = scenario.request
    env = (
        {"ONEX_ENVIRONMENT": GROUP_ENV, "KAFKA_INSTANCE_ID": GROUP_INSTANCE}
        if environment is None
        else environment
    )
    apply_counters = ProjectionApplyCounters()
    flow_counters = ConsumerFlowCounters()
    with (
        patch.dict(os.environ, env),
        patch(f"{MONITOR}._discover_contracts", side_effect=scenario.discovered),
        patch(
            f"{MONITOR}._filter_manifest_for_runtime_profile",
            side_effect=lambda manifest: manifest,
        ),
        patch(f"{MONITOR}._list_consumer_group_snapshots", scenario.listed),
        patch(
            f"{MONITOR}.select_projection_contracts",
            return_value=request.projections,
        ),
        patch(
            f"{MONITOR}.idle_watched_topics",
            return_value=frozenset(request.idle_topics),
        ),
        patch(
            f"{MONITOR}.deferral.awaiting_first_request",
            return_value=frozenset(request.awaiting_first_request),
        ),
        patch(
            f"{MONITOR}.projections_with_no_live_dispatcher",
            return_value=scenario.nonwriting,
        ),
        patch(f"{MONITOR}.get_projection_apply_counters", return_value=apply_counters),
        patch(f"{MONITOR}.get_consumer_flow_counters", return_value=flow_counters),
        patch(f"{MONITOR}.resolve_runtime_lane", return_value=None),
    ):
        yield


def build_monitor(
    scenario: Scenario,
    *,
    bus: ScenarioBus | None = None,
    attach_verdict: Any = None,
    environment: str = GROUP_ENV,
    instance_id: str | None = GROUP_INSTANCE,
) -> ServiceRuntimeHealthMonitor:
    """The monitor as the kernel is to build it."""
    build: Any = ServiceRuntimeHealthMonitor
    return cast(
        "ServiceRuntimeHealthMonitor",
        build(
            event_bus=bus if bus is not None else ScenarioBus(scenario.request),
            bootstrap_servers=scenario.addressed,
            check_interval_seconds=300.0,
            boot_grace_seconds=0.0,
            attach_verdict=attach_verdict or HandlerConsumerAttachVerdictCompute(),
            environment=environment,
            instance_id=instance_id,
        ),
    )


async def cycle(
    scenario: Scenario,
    *,
    environ: dict[str, str] | None = None,
    **monitor: Any,
) -> ModelRuntimeHealthCheckEvent:
    """One cycle of a freshly built monitor over ``scenario``."""
    built = build_monitor(scenario, **monitor)
    with stubbed_readings(scenario, environment=environ):
        return await built.run_once()


def comparable(event: ModelRuntimeHealthCheckEvent) -> dict[str, Any]:
    """The whole event, without the two fields that differ on every cycle."""
    data = event.model_dump(mode="json")
    del data["correlation_id"], data["timestamp"]
    return data


class FailingVerdict:
    """The node, until ``failing`` is set; then every call raises."""

    def __init__(self) -> None:
        self.failing: Exception | None = None
        self.calls = 0
        self._node = HandlerConsumerAttachVerdictCompute()

    def handle(self, request: Any) -> Any:
        self.calls += 1
        if self.failing is not None:
            raise self.failing
        return self._node.handle(request)

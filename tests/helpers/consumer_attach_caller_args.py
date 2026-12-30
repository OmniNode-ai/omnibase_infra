# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Constructor arguments the health monitor and readiness gate take (OMN-28648)."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import TypedDict, cast
from unittest.mock import MagicMock, patch

from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.models.health.model_expected_group import ModelExpectedGroup
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
    grade_attach_readiness,
)
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
    attach_contract_facts,
)
from omnibase_infra.services.service_runtime_health_monitor import (
    ServiceRuntimeHealthMonitor,
    _expected_consumer_groups_from_manifest,
)

_MONITOR = "omnibase_infra.services.service_runtime_health_monitor"


class MonitorArgs(TypedDict):
    attach_verdict: HandlerConsumerAttachVerdictCompute
    environment: str
    instance_id: str | None


def monitor_args() -> MonitorArgs:
    """What the kernel would hand the monitor under the current environment."""
    return MonitorArgs(
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
        environment=os.environ.get("ONEX_ENVIRONMENT", "local"),
        instance_id=os.environ.get("KAFKA_INSTANCE_ID"),
    )


def gate_for_names(names: Iterable[str]) -> ContractAttachReadinessGate:
    """A gate whose required set is exactly ``names``."""
    return ContractAttachReadinessGate(
        tuple(
            ModelAttachContractFacts(
                name=name,
                subscribe_topics=(".".join(("onex", "cmd", "test", "attach", "v1")),),
                plugin_managed=False,
                has_handler_routing=True,
            )
            for name in sorted(names)
        ),
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
    )


def gate_for_manifest(manifest: ModelAutoWiringManifest) -> ContractAttachReadinessGate:
    """The gate the kernel builds for ``manifest``."""
    return ContractAttachReadinessGate(
        attach_contract_facts(manifest),
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
    )


def is_command_topic(topic: str) -> bool:
    """Whether a routed contract subscribing only ``topic`` is required."""
    facts = ModelAttachContractFacts(name="probe", subscribe_topics=(topic,))
    return bool(grade_attach_readiness((facts,), (), ()).required_contracts)


def expected_groups(manifest: ModelAutoWiringManifest) -> list[ModelExpectedGroup]:
    """The groups the monitor expects for ``manifest`` under :func:`monitor_args`."""
    args = monitor_args()
    return _expected_consumer_groups_from_manifest(
        manifest,
        environment=args["environment"],
        instance_id=args["instance_id"],
    )


async def _event_over(
    bus: object, *projections: object
) -> ModelRuntimeHealthCheckEvent:
    """One monitor cycle over an empty manifest and the given bus and projections."""
    manifest = ModelAutoWiringManifest(contracts=(), errors=())
    monitor = ServiceRuntimeHealthMonitor(
        **monitor_args(),
        event_bus=cast("ProtocolEventBusLike", bus),
        bootstrap_servers="",
        boot_grace_seconds=0.0,
    )
    with (
        patch(f"{_MONITOR}._discover_contracts", return_value=manifest),
        patch(f"{_MONITOR}.select_projection_contracts", return_value=projections),
    ):
        return await monitor.run_once()


async def monitor_dimension(bus: object, name: str) -> tuple[str, str]:
    """Status and detail the monitor publishes for one dimension of ``bus``."""
    event = await _event_over(bus)
    found = next(d for d in event.dimensions if d.name == name)
    return found.status, found.detail


async def attachment_reading(
    projections: tuple[object, ...], attached_topics: frozenset[str]
) -> tuple[int, str]:
    """Unattached count and attachment detail for a live registry of those topics."""
    bus = MagicMock(spec=ProtocolEventBusLike)
    bus.get_consumer_groups.return_value = {
        (topic, "base.v1"): f"base.v1.__t.{topic}" for topic in attached_topics
    }
    event = await _event_over(bus, *projections)
    detail = " ".join(
        d.detail for d in event.dimensions if d.name == "projection_attachment"
    )
    return event.unattached_projection_count, detail

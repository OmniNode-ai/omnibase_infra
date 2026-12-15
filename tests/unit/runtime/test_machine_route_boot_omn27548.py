# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27548 boot gate: the real gateway contract wires HandlerMachineRoute.

Loads the real contract manifest from disk, runs ``wire_from_manifest`` with the
container the kernel registers the session store and clock in, and asserts zero
failures with the route handler wired through its container-only constructor.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers.boot_machine_route_services import (
    register_machine_route_services,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_config import (
    ModelGatewayAttachConfig,
)
from omnibase_infra.nodes.node_gateway_attach_effect.services.store_gateway_session_memory import (
    StoreGatewaySessionMemory,
)
from omnibase_infra.runtime.auto_wiring import discover_contracts
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_real_gateway_contract_wires_the_route_handler_with_zero_failures() -> (
    None
):
    manifest = discover_contracts()
    gateway = [c for c in manifest.contracts if c.name == "node_gateway_attach_effect"]
    assert len(gateway) == 1
    narrowed = manifest.model_copy(update={"contracts": tuple(gateway)})

    store = StoreGatewaySessionMemory()
    container = ModelONEXContainer()
    shared: dict[str, object] = {
        "config": ModelGatewayAttachConfig(),
        "session_store": store,
        "secret_resolver": MagicMock(),
    }
    deps: dict[str, dict[str, object]] = {
        name: dict(shared)
        for name in (
            "HandlerGatewayAttach",
            "HandlerGatewayHeartbeat",
            "HandlerGatewayDetach",
        )
    }
    # The kernel's boot step registers the shared store and the clock.
    await register_machine_route_services(container, deps)

    bus = EventBusInmemory()
    await bus.start()
    engine = MessageDispatchEngine()
    report = await wire_from_manifest(
        manifest=narrowed,
        dispatch_engine=engine,
        event_bus=bus,
        container=container,
        subscribe_immediately=False,
        materialized_explicit_dependencies=deps,
    )

    assert report.total_failed == 0, report
    assert report.total_wired == 1
    assert "HandlerMachineRoute" in repr(report)

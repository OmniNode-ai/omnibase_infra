# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27701: the handler the kernel wires reads the kernel's container, not an empty stand-in.

Read on the lab Kubernetes stability runtime 2026-12-26: a command on
``onex.cmd.platform.c28-consumer-flow-check.v1`` was dispatched and answered ``could_not_run``,
"the runtime's container does not carry a C28 lane reader: ServiceResolutionError". The handler's
``container`` parameter has a default for the local runtime, so the kernel's wiring passed none.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_core.services.service_handler_resolver import ServiceHandlerResolver
from omnibase_core.services.service_local_handler_ownership_query import (
    ServiceLocalHandlerOwnershipQuery,
)
from omnibase_infra.handlers.handler_c28_consumer_flow import HandlerC28ConsumerFlow
from omnibase_infra.runtime.auto_wiring.handler_wiring import _prepare_handler_wiring
from omnibase_infra.runtime.auto_wiring.models import (
    ModelContractVersion,
    ModelDiscoveredContract,
    ModelEventBusWiring,
    ModelHandlerRef,
    ModelHandlerRouting,
    ModelHandlerRoutingEntry,
)

pytestmark = pytest.mark.unit

_COMMAND = "onex.cmd.platform.c28-consumer-flow-check.v1"
_DONE = "onex.evt.platform.c28-consumer-flow-checked.v1"


def _contract() -> ModelDiscoveredContract:
    return ModelDiscoveredContract(
        name="node_c28_consumer_flow_effect",
        node_type="EFFECT_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=Path("/fake/contract.yaml"),
        entry_point_name="node_c28_consumer_flow_effect",
        package_name="omnibase_infra",
        event_bus=ModelEventBusWiring(
            subscribe_topics=(_COMMAND,), publish_topics=(_DONE,)
        ),
        handler_routing=ModelHandlerRouting(
            routing_strategy="payload_type_match",
            handlers=(
                ModelHandlerRoutingEntry(
                    handler=ModelHandlerRef(
                        name="HandlerC28ConsumerFlow",
                        module="omnibase_infra.handlers.handler_c28_consumer_flow",
                    ),
                ),
            ),
        ),
    )


@pytest.mark.parametrize(
    "pre_resolved", [None, {}], ids=["single-phase", "kernel-two-phase"]
)
@pytest.mark.asyncio
async def test_the_wired_handler_holds_the_kernel_container(
    pre_resolved: dict[str, object] | None,
) -> None:
    kernel_container = ModelONEXContainer()
    held: list[object] = []

    async def _record(self: HandlerC28ConsumerFlow, *_args: object) -> None:
        held.append(self._container)

    contract = _contract()
    assert contract.handler_routing is not None
    with patch.object(HandlerC28ConsumerFlow, "handle", _record):
        prepared = _prepare_handler_wiring(
            contract=contract,
            entry=contract.handler_routing.handlers[0],
            dispatch_engine=None,
            resolver=ServiceHandlerResolver(),
            ownership_query=ServiceLocalHandlerOwnershipQuery(
                local_node_names=frozenset({contract.name})
            ),
            event_bus=None,
            container=kernel_container,
            pre_resolved_handlers=pre_resolved,
        )
        await prepared.dispatcher(
            ModelEventEnvelope[dict[str, str]](
                payload={"compose_project": "omnibase-infra-stability"},
                event_type="platform.c28-consumer-flow-check",
            )
        )

    assert held == [kernel_container]


def test_a_runtime_with_no_container_still_constructs_the_handler() -> None:
    """The local runtime passes no container; the handler keeps its own."""
    assert isinstance(HandlerC28ConsumerFlow()._container, ModelONEXContainer)

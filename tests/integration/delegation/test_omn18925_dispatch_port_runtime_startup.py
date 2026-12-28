# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Runtime start-up test for the deployed delegation dispatch port.

Wires a consumer handler that requires a ``dispatch_port`` together with
the real ``node_delegation_dispatch_port_effect`` contract through the
real ``wire_from_manifest`` path and asserts the injected port is the
real runtime implementation backed by its terminal handler.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers.handler_delegation_dispatch_port import (
    RuntimeDelegationDispatchPort,
)
from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    HandlerDelegationDispatchTerminal,
)
from omnibase_infra.runtime.auto_wiring.discovery import (
    discover_contracts_from_paths,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.protocols.protocol_delegation_dispatch_port import (
    ProtocolDelegationDispatchPort,
)

pytestmark = pytest.mark.integration

_CONSUMER_NODE_NAME = "node_omn18925_dispatch_port_consumer"
_CONSUMER_TOPIC = "onex.cmd.omnimarket.dispatch_port_consumer.v1"
_HANDLER_MODULE = (
    "tests.integration.delegation.test_omn18925_dispatch_port_runtime_startup"
)

_CONSUMER_CONTRACT_YAML = f"""\
name: {_CONSUMER_NODE_NAME}
version: "1.0.0"
node_type: EFFECT_GENERIC
description: Consumer node requiring the delegation dispatch port.
handler_routing:
  handlers:
    - handler:
        module: {_HANDLER_MODULE}
        name: DispatchPortConsumerHandler
      subscribe_topics:
        - {_CONSUMER_TOPIC}
      message_category: command
event_bus:
  subscribe_topics:
    - {_CONSUMER_TOPIC}
  publish_topics: []
"""


class DispatchPortConsumerHandler:
    """Consumer handler whose constructor requires the delegation port."""

    last_dispatch_port: ProtocolDelegationDispatchPort | None = None

    def __init__(self, dispatch_port: ProtocolDelegationDispatchPort) -> None:
        self.dispatch_port = dispatch_port
        DispatchPortConsumerHandler.last_dispatch_port = dispatch_port

    async def handle(self, message: object) -> dict[str, object]:
        return {"handled": True, "message": message}


def _real_port_contract_path() -> Path:
    return (
        Path(__file__).resolve().parents[3]
        / "src"
        / "omnibase_infra"
        / "nodes"
        / "node_delegation_dispatch_port_effect"
        / "contract.yaml"
    )


@pytest.mark.asyncio
async def test_dispatch_port_wired_at_runtime_startup(tmp_path: Path) -> None:
    DispatchPortConsumerHandler.last_dispatch_port = None

    consumer_dir = tmp_path / _CONSUMER_NODE_NAME
    consumer_dir.mkdir(parents=True)
    consumer_contract = consumer_dir / "contract.yaml"
    consumer_contract.write_text(_CONSUMER_CONTRACT_YAML, encoding="utf-8")

    manifest = discover_contracts_from_paths(
        [consumer_contract, _real_port_contract_path()]
    )
    assert not manifest.errors, manifest.errors
    assert {c.name for c in manifest.contracts} >= {_CONSUMER_NODE_NAME}

    event_bus = EventBusInmemory(environment="test", group="omn18925-startup")
    await event_bus.start()
    try:
        dispatch_engine = MessageDispatchEngine()
        container = ModelONEXContainer()
        report = await wire_from_manifest(
            manifest=manifest,
            dispatch_engine=dispatch_engine,
            event_bus=event_bus,
            environment="test",
            container=container,
            subscribe_immediately=False,
        )
    finally:
        await event_bus.close()

    assert report.total_failed == 0, [
        (r.contract_name, r.outcome, r.reason) for r in report.results
    ]
    consumer_results = [
        r for r in report.results if r.contract_name == _CONSUMER_NODE_NAME
    ]
    assert len(consumer_results) == 1
    assert consumer_results[0].outcome.value == "wired"

    injected = DispatchPortConsumerHandler.last_dispatch_port
    assert isinstance(injected, RuntimeDelegationDispatchPort)
    assert isinstance(injected._terminal, HandlerDelegationDispatchTerminal)

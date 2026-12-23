# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28106 AC1: the gateway session event says which models the machine serves.

The cloud learns that a tenant machine can answer a request only from the session
events, so the assertions are on the records that reach the session topic. The
real contract is wired by the runtime's own ``wire_from_manifest`` with the real
handlers, and Keycloak is the only thing faked.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import SecretStr, ValidationError

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.handlers.boot_machine_route_services import (
    register_machine_route_services,
)
from omnibase_infra.nodes.node_gateway_attach_effect.handlers.handler_gateway_attach import (
    HandlerGatewayAttach,
    ServedModelsLimitError,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_config import (
    ModelGatewayAttachConfig,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_request import (
    ModelGatewayAttachRequest,
)
from omnibase_infra.nodes.node_gateway_attach_effect.services.store_gateway_session_memory import (
    StoreGatewaySessionMemory,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from tests.unit.nodes.node_gateway_attach_effect._jwt_test_support import (
    TENANT_KID,
    generate_key_material,
    jwks_response_body,
    sign_claims,
)
from tests.unit.nodes.node_gateway_attach_effect.test_handlers import (
    ISSUER,
    TENANT_ID,
    _claims,
    _FakeResponse,
    _FakeSecretResolver,
    _introspection_active,
    _patch_client,
)

pytestmark = pytest.mark.unit

ATTACH_TOPIC = "onex.cmd.omnibase-infra.gateway-attach-request.v1"
HEARTBEAT_TOPIC = "onex.cmd.omnibase-infra.gateway-heartbeat-request.v1"
SESSION_TOPIC = "onex.evt.omnibase-infra.gateway-session.v1"
MODELS = ["model-b", "model-a"]
_CONTRACT = (
    Path(__file__).parents[4]
    / "src/omnibase_infra/nodes/node_gateway_attach_effect/contract.yaml"
)
_ANSWER_WAIT_SECONDS = 10


def _dependencies(
    config: ModelGatewayAttachConfig, store: StoreGatewaySessionMemory
) -> dict[str, Any]:
    return {
        "config": config,
        "session_store": store,
        "secret_resolver": _FakeSecretResolver(
            {
                config.keycloak_issuer_ref: ISSUER,
                config.keycloak_introspection_ref: "https://keycloak.example/introspect",
                config.keycloak_jwks_ref: "https://keycloak.example/jwks",
                f"{config.keycloak_admin_client_ref}.client_id": "admin-cli",
                f"{config.keycloak_admin_client_ref}.client_secret": "unused",
            }
        ),
    }


class _Gateway:
    """The gateway attach contract, wired by the runtime on one bus."""

    def __init__(self, bus: EventBusInmemory, bearer: str) -> None:
        self._bus = bus
        self._bearer = bearer
        self._seen: list[dict[str, object]] = []
        self._arrived = asyncio.Event()

    async def start(self, store: StoreGatewaySessionMemory) -> None:
        shared = _dependencies(ModelGatewayAttachConfig(), store)
        dependencies = {
            name: dict(shared)
            for name in (
                "HandlerGatewayAttach",
                "HandlerGatewayHeartbeat",
                "HandlerGatewayDetach",
            )
        }
        container = ModelONEXContainer()
        await register_machine_route_services(container, dependencies)
        await self._bus.subscribe(
            SESSION_TOPIC, group_id="omn28106", on_message=self._collect
        )
        engine = MessageDispatchEngine()
        await wire_from_manifest(
            discover_contracts_from_paths([_CONTRACT]),
            engine,
            event_bus=self._bus,
            environment="local",
            container=container,
            materialized_explicit_dependencies=dependencies,
        )
        engine.freeze()

    async def _collect(self, message: ModelEventMessage) -> None:
        envelope = ModelEventEnvelope[object].model_validate_json(message.value)
        assert isinstance(envelope.payload, dict)
        self._seen.append(envelope.payload)
        self._arrived.set()

    async def ask(self, topic: str, body: dict[str, object]) -> dict[str, object]:
        """Publish one command and return the payload the session topic carries for it."""
        self._arrived.clear()
        command = ModelEventEnvelope[object](
            payload={**body, "access_token": self._bearer},
            correlation_id=uuid4(),
            event_type=topic.removeprefix("onex.cmd.").removesuffix(".v1"),
        )
        await self._bus.publish(topic, None, command.model_dump_json().encode(), None)
        await asyncio.wait_for(self._arrived.wait(), _ANSWER_WAIT_SECONDS)
        return self._seen[-1]


async def _attach_then_heartbeat(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, object]
) -> tuple[StoreGatewaySessionMemory, dict[str, object], dict[str, object]]:
    key = generate_key_material(TENANT_KID)
    _patch_client(
        monkeypatch,
        get_result=_FakeResponse(200, jwks_response_body(key)),
        post_result=_introspection_active(),
    )
    store = StoreGatewaySessionMemory()
    bus = EventBusInmemory(environment="test", group="omn28106-gateway")
    await bus.start()
    try:
        gateway = _Gateway(bus, sign_claims(key, _claims()))
        await gateway.start(store)
        attached = await gateway.ask(ATTACH_TOPIC, body)
        session = attached["session"]
        assert isinstance(session, dict)
        beat = await gateway.ask(HEARTBEAT_TOPIC, {"session_id": session["session_id"]})
    finally:
        await bus.close()
    return store, attached, beat


@pytest.mark.asyncio
async def test_attach_carries_served_models_to_the_session_topic_and_every_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, attached, beat = await _attach_then_heartbeat(
        monkeypatch, {"edge_instance_id": "machine-a", "served_models": MODELS}
    )

    (stored,) = await store.list_by_tenant(TENANT_ID)
    assert stored.served_models == tuple(MODELS)
    for payload, event_type in ((attached, "ATTACHED"), (beat, "HEARTBEAT_OK")):
        event = payload["session_event"]
        assert isinstance(event, dict)
        assert event["event_type"] == event_type
        assert event["served_models"] == MODELS


@pytest.mark.asyncio
async def test_attach_carries_served_models_empty_when_the_machine_sends_no_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, attached, beat = await _attach_then_heartbeat(
        monkeypatch, {"edge_instance_id": "machine-a"}
    )

    for payload in (attached, beat):
        event = payload["session_event"]
        assert isinstance(event, dict)
        assert event["served_models"] == []


@pytest.mark.asyncio
async def test_attach_carries_served_models_only_up_to_the_declared_limit() -> None:
    config = ModelGatewayAttachConfig(max_served_models=1)
    store = StoreGatewaySessionMemory()
    handler = HandlerGatewayAttach(**_dependencies(config, store))

    with pytest.raises(ServedModelsLimitError, match="2 models, more than 1"):
        await handler.handle(
            ModelGatewayAttachRequest(
                access_token=SecretStr("not-read"),
                edge_instance_id="machine-a",
                served_models=tuple(MODELS),
            )
        )
    assert await store.list_by_tenant(TENANT_ID) == []


@pytest.mark.parametrize("names", [["m", "m"], [""], [" "]])
def test_attach_carries_served_models_refuses_a_repeated_or_blank_name(
    names: list[str],
) -> None:
    with pytest.raises(ValidationError, match="served_models"):
        ModelGatewayAttachRequest(
            access_token=SecretStr("not-read"),
            edge_instance_id="machine-a",
            served_models=tuple(names),
        )

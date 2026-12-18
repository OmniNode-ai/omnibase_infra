# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27600: the whole forwarder process, its inbound source from its container.

``run_gateway_forwarder`` runs here as the entry point runs it, on the shipped
contract, with the machine's in-memory bus registered the way the runtime kernel
registers it. The only stand-in is the cloud, behind an HTTP transport.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_core.models.runtime.model_transport_message import ModelTransportMessage
from omnibase_core.protocols.event_bus import (
    ProtocolEventBusPublisher,
    ProtocolEventBusSubscriber,
)
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayForwarderRuntimeConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services import (
    service_gateway_https_inbound_source,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    NodeGatewayDelivery,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
    NodeGatewayHttpsInboundSource,
    register_gateway_inbound_source,
    resolve_gateway_inbound_source,
)
from omnibase_infra.runtime import gateway_forwarder
from tests.helpers.gateway_attach_token import credential_document, fake_realm
from tests.helpers.gateway_https_edge import (
    COMMAND_TOPIC,
    KAFKA_LOCAL_BUS,
    RESPONSE_TOPIC,
    TENANT_SLUG,
    TOKEN,
    FakeCloud,
    command_record,
    edge_config,
    resolve_token,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def no_kafka(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any Kafka client this process builds is the failure under test."""

    def _refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an HTTPS forwarder built a Kafka client")

    monkeypatch.setattr(gateway_forwarder, "KafkaTransport", _refuse)
    monkeypatch.setattr(gateway_forwarder, "AIOKafkaAdminClient", _refuse)
    monkeypatch.setattr(gateway_forwarder, "ensure_topics_exist", _refuse)


async def _runtime_container() -> tuple[ModelONEXContainer, EventBusInmemory]:
    """A container holding the machine's bus under the keys the kernel registers."""
    bus = EventBusInmemory(environment="edge", group="runtime")
    await bus.start()
    container = ModelONEXContainer()
    for interface in (ProtocolEventBusPublisher, ProtocolEventBusSubscriber):
        await container.service_registry.register_instance(interface, bus)
    return container, bus


@contextlib.asynccontextmanager
async def _running(
    config: ModelGatewayForwarderRuntimeConfig,
    container: ModelONEXContainer,
    cloud: FakeCloud,
    resolve: Callable[[str], Awaitable[str | None]] | None = None,
) -> AsyncIterator[asyncio.Task[None]]:
    shutdown = asyncio.Event()
    process = asyncio.create_task(
        gateway_forwarder.run_gateway_forwarder(
            config,
            container=container,
            shutdown_event=shutdown,
            resolve_secret=resolve or resolve_token,
            http_client_factory=cloud.client,
        )
    )
    try:
        yield process
    finally:
        shutdown.set()
        await asyncio.wait_for(process, 10)


async def _until(
    condition: Callable[[], bool], process: asyncio.Task[None], seconds: float = 10
) -> None:
    deadline = asyncio.get_running_loop().time() + seconds
    while not condition():
        if process.done():
            await process
            raise AssertionError("the forwarder ended before the condition held")
        assert asyncio.get_running_loop().time() < deadline, "condition never held"
        await asyncio.sleep(0.01)


@pytest.mark.usefixtures("no_kafka")
@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_round_trip_on_the_machines_bus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pulled command reaches the node subscribed on the machine's bus, and the
    response that node publishes there leaves on the outbound leg."""
    command, record = command_record(prompt="2+2")
    cloud = FakeCloud(record)
    # The outbound leg mints its bearer from the machine credential (OMN-27802):
    # the realm is a fake, on the real clock, and the cloud admits what it minted.
    realm, _clock = fake_realm()
    realm.now = datetime.now(UTC)
    cloud.minted_bearers = realm.exchanged_tokens
    for module in (gateway_forwarder, service_gateway_https_inbound_source):
        monkeypatch.setattr(module, "GatewayTransportHttpx", lambda **_: realm)
    container, bus = await _runtime_container()
    config = edge_config(tmp_path)
    ingest_ref = config.forwarder.https_ingest.credential_ref

    async def _resolve(reference: str) -> str | None:
        return credential_document() if reference == ingest_ref else TOKEN

    await NodeGatewayDelivery.supply_https_inbound(
        container,
        config.forwarder,
        resolve_secret=_resolve,
        client_factory=cloud.client,
    )
    commands: list[ModelEventMessage] = []

    async def _inference_node(message: ModelEventMessage) -> None:
        commands.append(message)
        request = ModelEventEnvelope[dict[str, object]].model_validate_json(
            message.value
        )
        response = ModelEventEnvelope[dict[str, object]](
            payload={"content": "4", "tenant_id": request.payload["tenant_id"]},
            correlation_id=request.correlation_id,
            event_type="omnibase-infra.inference-response",
        )
        await bus.publish(
            RESPONSE_TOPIC, None, response.model_dump_json().encode("utf-8")
        )

    await bus.subscribe(COMMAND_TOPIC, on_message=_inference_node, group_id="inference")

    def _responses() -> list[dict[str, object]]:
        wire_topic = f"tenant-{TENANT_SLUG}.{RESPONSE_TOPIC}"
        return [item for item in cloud.ingested if item["topic"] == wire_topic]

    async with _running(config, container, cloud, _resolve) as process:
        await _until(lambda: bool(_responses()), process)
        await _until(lambda: "1" in cloud.cursors_seen, process)

    assert [message.topic for message in commands] == [COMMAND_TOPIC]
    assert json.loads(commands[0].value)["envelope_id"] == str(command.envelope_id)
    (answer,) = _responses()
    body = json.loads(base64.b64decode(str(answer["value"])))
    assert body["payload"]["content"] == "4"
    assert body["correlation_id"] == str(command.correlation_id)


class _ContainerSource:
    """A source only the container knows about."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def start(self) -> None:
        self.calls.append("start")

    async def close(self) -> None:
        self.calls.append("close")

    async def poll(
        self, *, max_messages: int, timeout_ms: int
    ) -> Sequence[ModelTransportMessage]:
        self.calls.append("poll")
        await asyncio.sleep(0.01)
        return ()

    async def commit(self, message: object) -> None:
        raise AssertionError("nothing was polled")

    async def nack(self, message: object) -> None:
        raise AssertionError("nothing was polled")


@pytest.mark.usefixtures("no_kafka")
@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_is_the_one_polled(
    tmp_path: Path,
) -> None:
    container, _bus = await _runtime_container()
    source = _ContainerSource()
    await register_gateway_inbound_source(container, source)
    cloud = FakeCloud()
    async with _running(edge_config(tmp_path), container, cloud) as process:
        await _until(lambda: "poll" in source.calls, process)
    assert source.calls[0] == "start"
    assert source.calls[-1] == "close"
    assert cloud.pulls == []


@pytest.mark.usefixtures("no_kafka")
@pytest.mark.parametrize(
    ("with_bus", "missing"),
    [(True, "ProtocolGatewayConsumer"), (False, "ProtocolEventBusPublisher")],
)
@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_has_no_fallback(
    tmp_path: Path, with_bus: bool, missing: str
) -> None:
    container = (await _runtime_container())[0] if with_bus else ModelONEXContainer()
    with pytest.raises(Exception, match=missing):
        await gateway_forwarder.run_gateway_forwarder(
            edge_config(tmp_path),
            container=container,
            shutdown_event=asyncio.Event(),
            resolve_secret=resolve_token,
            http_client_factory=FakeCloud().client,
        )


def test_gateway_inbound_source_from_container_leaves_only_the_local_broker(
    tmp_path: Path,
) -> None:
    """A machine whose own bus is a broker: one Kafka leg, and it is the local one."""
    config = edge_config(tmp_path, local_bus=KAFKA_LOCAL_BUS)
    bindings, transports = gateway_forwarder.build_gateway_transports(config)
    assert set(transports) == {"local"}
    assert {binding.broker for binding in bindings.bindings} == {"local"}
    assert config.cloud_bus is None


@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_is_registered_by_the_entry_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``onex-gateway-forwarder`` itself puts the HTTPS source in the container."""
    config = edge_config(tmp_path, local_bus=KAFKA_LOCAL_BUS)
    supplied: list[object] = []

    async def _resolver(**_kwargs: object) -> object:
        return object()

    async def _secret(_resolver: object, reference: str) -> str | None:
        return await resolve_token(reference)

    async def _run(
        _config: object, *, container: ModelONEXContainer, **_kwargs: object
    ) -> None:
        supplied.append(await resolve_gateway_inbound_source(container))

    monkeypatch.setattr(
        gateway_forwarder,
        "load_gateway_forwarder_runtime_config",
        lambda *_a, **_k: config,
    )
    monkeypatch.setattr(
        gateway_forwarder, "build_gateway_https_secret_resolver", _resolver
    )
    monkeypatch.setattr(gateway_forwarder, "resolve_gateway_https_secret", _secret)
    monkeypatch.setattr(gateway_forwarder, "run_gateway_forwarder", _run)
    health = str(tmp_path / "health.json")
    args = gateway_forwarder._build_parser().parse_args(
        [
            "--config",
            "x",
            "--egress-health-file",
            health,
            "--lane-mirror-health-file",
            health,
        ]
    )
    await gateway_forwarder._async_main(args)
    assert [type(source) for source in supplied] == [NodeGatewayHttpsInboundSource]

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27600: the forwarder pulls cloud commands over HTTPS from a cursor.

The inbound source is supplied by the container and satisfies the existing
``ProtocolGatewayConsumer`` surface, so the delivery node's trust boundary and
durable acknowledgement order are the ones under test. The local publish goes
to the bus the container supplies -- the in-memory bus here.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import httpx
import pytest
import yaml

from omnibase_core.container import ModelONEXContainer
from omnibase_core.enums import EnumInjectionScope
from omnibase_core.models.contracts.model_ingest_contract import compute_event_id
from omnibase_core.models.core.model_envelope_metadata import ModelEnvelopeMetadata
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_core.protocols.event_bus.protocol_event_bus import ProtocolEventBus
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventHeaders
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.idempotency import StoreIdempotencyInmemory
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayCanaryConfig,
    ModelGatewayCloudBusConfig,
    ModelGatewayForwarderConfig,
    ModelGatewayForwarderRuntimeConfig,
    ModelGatewayHttpsIngestConfig,
    ModelGatewayHttpsPullConfig,
    ModelGatewayMirrorTopics,
    ModelGatewayTenantIdentity,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    NodeGatewayDelivery,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_event_bus_publisher import (
    NodeGatewayEventBusPublisher,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_forwarder import (
    ServiceGatewayForwarder,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_pull_source import (
    NodeGatewayHttpsPullSource,
    register_gateway_inbound_source,
    resolve_gateway_inbound_source,
    select_gateway_inbound_source,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_lane_mirror_bus_source import (
    NodeLaneMirrorBusSource,
)
from omnibase_infra.runtime.gateway_forwarder import build_gateway_transports

pytestmark = [pytest.mark.unit]

REPO = Path(__file__).resolve().parents[4]
TENANT_ID = UUID("11111111-1111-1111-1111-111111111111")
PRINCIPAL_ID = "t-33333333333333333333333333333333"
REQUEST_TOPIC = "onex.cmd.omnibase-infra.delegation-inference-request.v1"
RESPONSE_TOPIC = "onex.evt.omnibase-infra.inference-response.v1"
UNDECLARED_TOPIC = "onex.cmd.omnibase-infra.not-mirrored.v1"
PULL_URL = "https://door.example.invalid/v1/gateway/batch-pull"
CLOUD_REF = "gateway.cloud.kafka.broker"


def _forwarder_config(
    tmp_path: Path, *, https: bool = True
) -> ModelGatewayForwarderConfig:
    return ModelGatewayForwarderConfig(
        tenant_identity=ModelGatewayTenantIdentity(
            tenant_id=TENANT_ID, tenant_slug="acme", principal_id=PRINCIPAL_ID
        ),
        cloud_bus=ModelGatewayCloudBusConfig(
            broker_provider_id=UUID("22222222-2222-2222-2222-222222222222"),
            cloud_broker_ref=CLOUD_REF,
            cloud_auth_ref="gateway.cloud.kafka.msk_iam",
            acl_provisioner_ref="gateway.cloud.kafka.authorization",
            msk_region_ref="gateway.cloud.kafka.msk_region",
            sasl_mechanism="AWS_MSK_IAM",
        ),
        local_transport_flavor="containerized",
        dedupe_store_path=tmp_path / "dedupe.sqlite3",
        mirror_topics=ModelGatewayMirrorTopics(
            inbound=(REQUEST_TOPIC,),
            outbound=(RESPONSE_TOPIC, "onex.evt.omnibase-infra.gateway-heartbeat.v1"),
        ),
        canary=ModelGatewayCanaryConfig(
            topic="onex.evt.omnibase-infra.gateway-canary.v1",
            cadence_seconds=30,
            produce_deadline_seconds=8,
            readback_deadline_seconds=12,
        ),
        https_ingest=ModelGatewayHttpsIngestConfig(
            ingest_url="https://door.example.invalid/v1/gateway/batch-ingest",
            ingest_url_ref="gateway.cloud.https.ingest_url",
            ingest_auth_ref="gateway.cloud.https.gateway_token",
            idempotency_key="event_id",
            max_batch_records=50,
            request_timeout_seconds=5,
            retry_initial_seconds=1,
            retry_max_seconds=5,
        )
        if https
        else None,
        https_pull=ModelGatewayHttpsPullConfig(
            pull_url=PULL_URL,
            runtime_id="runtime-acme-1",
            cursor_path=tmp_path / "inbound.cursor",
            wait_seconds=0,
        )
        if https
        else None,
    )


def _runtime_config(
    tmp_path: Path, *, https: bool = True
) -> ModelGatewayForwarderRuntimeConfig:
    def bus(servers: str) -> ModelKafkaEventBusConfig:
        return ModelKafkaEventBusConfig(
            bootstrap_servers=servers,
            environment="gateway",
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            security_protocol="SASL_SSL",
            sasl_mechanism="AWS_MSK_IAM",
            msk_region="us-east-1",
        )

    return ModelGatewayForwarderRuntimeConfig(
        forwarder=_forwarder_config(tmp_path, https=https),
        local_bus=bus("local-redpanda:9092").model_copy(
            update={"security_protocol": "PLAINTEXT", "sasl_mechanism": None}
        ),
        cloud_bus=bus("cloud-broker.invalid:9098"),
    )


def _record(
    *,
    topic: str = REQUEST_TOPIC,
    tenant_id: UUID = TENANT_ID,
    principal_id: str = PRINCIPAL_ID,
) -> dict[str, object]:
    envelope = ModelEventEnvelope[dict[str, object]](
        envelope_id=uuid4(),
        correlation_id=uuid4(),
        event_type="DelegationInferenceRequest",
        payload={"prompt": "hello"},
        metadata=ModelEnvelopeMetadata(
            tags={
                "source_tenant_id": str(tenant_id),
                "source_tenant_principal_id": principal_id,
            }
        ),
    )
    value = envelope.model_dump_json().encode("utf-8")
    key = b"key-1"
    headers = {"message-id": str(envelope.envelope_id)}
    return {
        "event_id": compute_event_id(
            topic, key, value, {k: v.encode() for k, v in headers.items()}
        ),
        "topic": topic,
        "key": base64.b64encode(key).decode("ascii"),
        "headers": headers,
        "value": base64.b64encode(value).decode("ascii"),
    }


class _Door:
    """The cloud door's batch-pull route: one batch, then 204 past its cursor."""

    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.cursors: list[str | None] = []
        self.tokens: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/gateway/batch-pull"
        assert request.url.params["runtime_id"] == "runtime-acme-1"
        cursor = request.url.params.get("cursor")
        self.cursors.append(cursor)
        self.tokens.append(request.headers.get("authorization"))
        if cursor is None:
            return httpx.Response(
                200, json={"records": self.records, "next_cursor": "c1"}
            )
        return httpx.Response(204)


class _RecordingPublisher:
    def __init__(self) -> None:
        self.published: list[str] = []

    async def publish(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: object | None = None,
    ) -> None:
        self.published.append(topic)


class _RefusingPublisher:
    async def publish(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: object | None = None,
    ) -> None:
        raise RuntimeError("dead-letter route refused the record")


class _IdleConsumer:
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def poll(self, *, max_messages: int, timeout_ms: int) -> tuple[()]:
        return ()

    async def commit(self, message: object) -> None: ...
    async def nack(self, message: object) -> None: ...


def _source(
    tmp_path: Path,
    door: Callable[[httpx.Request], httpx.Response],
    *,
    dead_letter: _RecordingPublisher | _RefusingPublisher | None = None,
) -> NodeGatewayHttpsPullSource:
    config = _forwarder_config(tmp_path)
    assert config.https_pull is not None
    return NodeGatewayHttpsPullSource(
        config=config.https_pull,
        tenant_slug="acme",
        client=httpx.AsyncClient(transport=httpx.MockTransport(door)),
        auth_token="test-token",
        dead_letter=dead_letter or _RecordingPublisher(),
    )


async def _local_bus() -> tuple[EventBusInmemory, dict[str, list[bytes]]]:
    bus = EventBusInmemory(environment="acme", group="runtime")
    await bus.start()
    seen: dict[str, list[bytes]] = {}
    identity = ModelNodeIdentity(
        env="acme", service="omnibase_infra", node_name="subscriber", version="v1"
    )
    for topic in (REQUEST_TOPIC, UNDECLARED_TOPIC):

        async def receive(message: object, topic: str = topic) -> None:
            seen.setdefault(topic, []).append(getattr(message, "value", b""))

        await bus.subscribe(topic, identity, receive)
    return bus, seen


class _CrashingStore(StoreIdempotencyInmemory):
    """A process that dies after the local publish, before the commit."""

    async def mark_processed(self, *args: object, **kwargs: object) -> None:
        raise RuntimeError("crash between publish and commit")


def _delivery(
    tmp_path: Path,
    bus: EventBusInmemory,
    source: NodeGatewayHttpsPullSource,
    store: StoreIdempotencyInmemory | None = None,
) -> NodeGatewayDelivery:
    config = _forwarder_config(tmp_path)
    forwarder = ServiceGatewayForwarder(
        config=config,
        local_bus=NodeGatewayEventBusPublisher(event_bus=cast("ProtocolEventBus", bus)),
        cloud_bus=_RecordingPublisher(),
    )
    return NodeGatewayDelivery(
        config=config,
        forwarder=forwarder,
        local_consumer=_IdleConsumer(),
        cloud_consumer=source,
        idempotency_store=store or StoreIdempotencyInmemory(),
    )


async def _pull_once(
    delivery: NodeGatewayDelivery, source: NodeGatewayHttpsPullSource
) -> None:
    messages = await source.poll(max_messages=1, timeout_ms=10)
    await delivery.deliver_messages("inbound", source, messages)


# --- AC1 --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_https_builds_no_cloud_kafka(
    tmp_path: Path,
) -> None:
    config = _runtime_config(tmp_path)
    bindings, transports = build_gateway_transports(config)

    assert "cloud" not in transports
    assert all(binding.broker != CLOUD_REF for binding in bindings.bindings)

    source = _source(tmp_path, _Door([]))
    container = ModelONEXContainer()
    await register_gateway_inbound_source(container, source)
    resolved = await resolve_gateway_inbound_source(container)

    assert resolved is source
    assert select_gateway_inbound_source(config.forwarder, transports, resolved) is (
        source
    )
    with pytest.raises(ValueError, match="supplied by the container"):
        select_gateway_inbound_source(config.forwarder, transports, None)


@pytest.mark.asyncio
async def test_gateway_inbound_source_from_container_on_the_runtime_path(
    tmp_path: Path,
) -> None:
    """The runtime path registers the pull source and takes what resolves."""
    config = _runtime_config(tmp_path)
    _, transports = build_gateway_transports(config)
    container = ModelONEXContainer()
    secrets: list[str] = []

    async def resolve_secret(ref: str) -> str | None:
        secrets.append(ref)
        return "test-token"

    inbound = await NodeGatewayDelivery.open_inbound_source(
        config.forwarder, transports, container, _RecordingPublisher(), resolve_secret
    )

    assert isinstance(inbound, NodeGatewayHttpsPullSource)
    assert await resolve_gateway_inbound_source(container) is inbound
    assert secrets == ["gateway.cloud.https.gateway_token"]

    fallback = _RecordingPublisher()
    assert await NodeGatewayDelivery.local_bus_publisher(None, fallback) is fallback
    assert await NodeGatewayDelivery.local_bus_publisher(container, fallback) is (
        fallback
    )
    bus = EventBusInmemory(environment="acme", group="runtime")
    await container.service_registry.register_instance(
        interface=cast("type[object]", ProtocolEventBus),
        instance=bus,
        scope=EnumInjectionScope.GLOBAL,
    )
    assert isinstance(
        await NodeGatewayDelivery.local_bus_publisher(container, fallback),
        NodeGatewayEventBusPublisher,
    )


def test_gateway_inbound_source_from_container_kafka_leg_unchanged(
    tmp_path: Path,
) -> None:
    """Positive control: without https_pull the cloud Kafka inbound leg stays."""
    config = _runtime_config(tmp_path, https=False)
    bindings, transports = build_gateway_transports(config)

    assert "cloud" in transports
    assert any(binding.broker == CLOUD_REF for binding in bindings.bindings)
    assert (
        select_gateway_inbound_source(config.forwarder, transports, None)
        is transports["cloud"]
    )


# --- AC2 --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_moves_after_local_publish(
    tmp_path: Path,
) -> None:
    """A pulled command lands on the container's bus; then the cursor moves."""
    door = _Door([_record()])
    source = _source(tmp_path, door)
    await source.start()
    bus, seen = await _local_bus()
    delivery = _delivery(tmp_path, bus, source)

    messages = await source.poll(max_messages=1, timeout_ms=10)
    assert len(messages) == 1
    assert source.cursor is None
    assert not (tmp_path / "inbound.cursor").exists()

    await delivery.deliver_messages("inbound", source, messages)

    assert len(seen[REQUEST_TOPIC]) == 1
    assert (tmp_path / "inbound.cursor").read_text() == "c1"
    await _pull_once(delivery, source)
    assert door.cursors == [None, "c1"]
    assert door.tokens == ["Bearer test-token", "Bearer test-token"]
    assert len(seen[REQUEST_TOPIC]) == 1


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_redelivers_after_crash(
    tmp_path: Path,
) -> None:
    """A crash between publish and commit leaves the cursor; nothing is lost."""
    door = _Door([_record()])
    crashed = _source(tmp_path, door)
    await crashed.start()
    bus, seen = await _local_bus()

    with pytest.raises(RuntimeError, match="crash between publish and commit"):
        await _pull_once(_delivery(tmp_path, bus, crashed, _CrashingStore()), crashed)
    assert len(seen[REQUEST_TOPIC]) == 1
    assert not (tmp_path / "inbound.cursor").exists()

    restarted = _source(tmp_path, door)
    await restarted.start()
    await _pull_once(_delivery(tmp_path, bus, restarted), restarted)

    assert door.cursors == [None, None]
    assert len(seen[REQUEST_TOPIC]) == 2
    assert (tmp_path / "inbound.cursor").read_text() == "c1"


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_chain_on_the_inmemory_bus(
    tmp_path: Path,
) -> None:
    """Cloud request -> machine bus -> answering node -> outbound leg -> cloud.

    The forwarder contract mirrors the request inbound and the response
    outbound. node_llm_delegation_call_effect (omnimarket) subscribes to the
    request and publishes the response; a stand-in with that subscription
    answers here, so the whole chain runs on one in-memory bus.
    """
    forwarder_contract = yaml.safe_load(
        (
            REPO / "src/omnibase_infra/nodes/node_bus_forwarder_effect/contract.yaml"
        ).read_text()
    )
    mirror = forwarder_contract["config"]["gateway_forwarder"]["mirror_topics"]
    assert REQUEST_TOPIC in mirror["inbound"]
    assert RESPONSE_TOPIC in mirror["outbound"]

    bus = EventBusInmemory(environment="acme", group="runtime")
    await bus.start()
    identity = ModelNodeIdentity(
        env="acme", service="omnibase_infra", node_name="responder", version="v1"
    )

    async def answer(message: object) -> None:
        request = ModelEventEnvelope[dict[str, object]].model_validate_json(
            getattr(message, "value", b"")
        )
        response = ModelEventEnvelope[dict[str, object]](
            envelope_id=uuid4(),
            correlation_id=request.correlation_id,
            event_type="InferenceResponse",
            payload={"tenant_id": request.payload["tenant_id"], "text": "answer"},
        )
        await bus.publish(
            RESPONSE_TOPIC,
            None,
            response.model_dump_json().encode("utf-8"),
            ModelEventHeaders(
                timestamp=datetime.now(UTC),
                source="responder",
                event_type="InferenceResponse",
                message_id=response.envelope_id,
            ),
        )

    await bus.subscribe(REQUEST_TOPIC, identity, answer)
    outbound_source = NodeLaneMirrorBusSource(
        event_bus=cast("ProtocolEventBus", bus),
        topics=(RESPONSE_TOPIC,),
        node_identity=identity,
    )
    await outbound_source.start()

    door = _Door([_record()])
    source = _source(tmp_path, door)
    await source.start()
    config = _forwarder_config(tmp_path)
    cloud = _RecordingPublisher()
    delivery = NodeGatewayDelivery(
        config=config,
        forwarder=ServiceGatewayForwarder(
            config=config,
            local_bus=NodeGatewayEventBusPublisher(
                event_bus=cast("ProtocolEventBus", bus)
            ),
            cloud_bus=cloud,
        ),
        local_consumer=outbound_source,
        cloud_consumer=source,
        idempotency_store=StoreIdempotencyInmemory(),
    )

    await _pull_once(delivery, source)
    assert (tmp_path / "inbound.cursor").read_text() == "c1"
    responses = await outbound_source.poll(max_messages=1, timeout_ms=1000)
    assert [m.topic for m in responses] == [RESPONSE_TOPIC]
    await delivery.deliver_messages("outbound", outbound_source, responses)

    assert cloud.published == [f"tenant-acme.{RESPONSE_TOPIC}"]
    await outbound_source.close()


# --- AC3 --------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("record", "reason"),
    [
        (
            _record(tenant_id=UUID("99999999-9999-9999-9999-999999999999")),
            "tenant_id does not match attached tenant",
        ),
        (
            _record(topic=UNDECLARED_TOPIC),
            f"not declared for inbound mirroring: {UNDECLARED_TOPIC}",
        ),
        (
            _record(topic=f"tenant-other.{REQUEST_TOPIC}"),
            f"tenant prefix: tenant-other.{REQUEST_TOPIC}",
        ),
    ],
    ids=["other-tenant", "undeclared-topic", "foreign-prefix"],
)
async def test_gateway_https_inbound_refuses_by_name(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    record: dict[str, object],
    reason: str,
) -> None:
    dead_letter = _RecordingPublisher()
    source = _source(tmp_path, _Door([record]), dead_letter=dead_letter)
    await source.start()
    bus, seen = await _local_bus()

    await _pull_once(_delivery(tmp_path, bus, source), source)

    assert seen == {}
    assert reason in caplog.text
    assert "GatewayRecordRefusedError" in caplog.text
    assert len(dead_letter.published) == 1
    assert (tmp_path / "inbound.cursor").read_text() == "c1"


@pytest.mark.asyncio
async def test_gateway_https_inbound_refuses_keep_cursor_when_dead_letter_fails(
    tmp_path: Path,
) -> None:
    """A refusal that cannot be dead-lettered retains the cursor, never skips."""
    source = _source(
        tmp_path,
        _Door([_record(topic=UNDECLARED_TOPIC)]),
        dead_letter=_RefusingPublisher(),
    )
    await source.start()
    bus, seen = await _local_bus()

    with pytest.raises(RuntimeError, match="quarantine was not durable"):
        await _pull_once(_delivery(tmp_path, bus, source), source)

    assert seen == {}
    assert not (tmp_path / "inbound.cursor").exists()


@pytest.mark.asyncio
async def test_gateway_https_inbound_refuses_mismatched_event_id(
    tmp_path: Path,
) -> None:
    """A record whose event_id does not match its bytes never reaches delivery."""
    record = {**_record(), "event_id": "0" * 64}
    source = _source(tmp_path, _Door([record]))
    await source.start()

    assert await source.poll(max_messages=1, timeout_ms=10) == ()
    assert (tmp_path / "inbound.cursor").read_text() == "c1"

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27600: the HTTPS inbound source, its cursor and its refusals.

Every delivery here goes through the real ``NodeGatewayDelivery`` and
``ServiceGatewayForwarder`` with the real SQLite marker store, so the ordering
under test is the running one: publish locally, mark, then move the cursor.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.idempotency import StoreIdempotencySqlite
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayForwarderConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_keeper import (
    NodeGatewayAttachKeeper,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_container_bus import (
    NodeGatewayContainerBus,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    NodeGatewayDelivery,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_forwarder import (
    ServiceGatewayForwarder,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
    NodeGatewayHttpsInboundSource,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_pull_cursor_adapter import (
    NodeGatewayPullCursor,
)
from tests.helpers.gateway_https_edge import (
    COMMAND_TOPIC,
    RESPONSE_TOPIC,
    RUNTIME_ID,
    TENANT_SLUG,
    FakeCloud,
    command_record,
    edge_config,
    resolve_token,
    wire_record,
)

pytestmark = pytest.mark.unit

_DLQ_TOPIC = "onex.dlq.omnibase-infra.commands.v1"


class _Crash(BaseException):
    """The process dying: nothing in the delivery path may catch it."""


class _Edge:
    """One run of the machine's forwarder; a second one on the same path is a restart."""

    def __init__(self, config: ModelGatewayForwarderConfig, cloud: FakeCloud) -> None:
        assert config.https_inbound is not None
        self.bus = EventBusInmemory(environment="edge", group="runtime")
        self.local = NodeGatewayContainerBus(
            publisher=self.bus,
            subscriber=self.bus,
            topics=(RESPONSE_TOPIC,),
            node_identity=ModelNodeIdentity(
                env="edge", service="infra", node_name="forwarder", version="v1"
            ),
        )
        self.cursor = NodeGatewayPullCursor(path=config.dedupe_store_path, scope="edge")
        self.source = NodeGatewayHttpsInboundSource(
            config=config.https_inbound,
            tenant_slug=config.tenant_identity.tenant_slug,
            resolve_token=resolve_token,
            cursor_store=self.cursor,
            client_factory=cloud.client,
            attach=NodeGatewayAttachKeeper(
                config=config.https_inbound,
                resolve_token=resolve_token,
                resolve_attach_token=resolve_token,
                client_factory=cloud.client,
            ),
        )
        self.markers = StoreIdempotencySqlite(config.dedupe_store_path)
        self.delivery = NodeGatewayDelivery(
            config=config,
            forwarder=ServiceGatewayForwarder(
                config=config, local_bus=self.local, cloud_bus=self.local
            ),
            local_consumer=self.local,
            cloud_consumer=self.source,
            idempotency_store=self.markers,
            dead_letter=self.local,
        )

    async def __aenter__(self) -> _Edge:
        await self.bus.start()
        await self.markers.start()
        await self.local.start()
        await self.source.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.source.close()
        await self.local.close()
        await self.markers.close()

    async def deliver_next(self) -> None:
        """What the inbound loop does once: poll one record, deliver it."""
        messages = await self.source.poll(max_messages=1, timeout_ms=5_000)
        await self.delivery.deliver_messages("inbound", self.source, messages)

    async def published(self, topic: str = COMMAND_TOPIC) -> list[ModelEventMessage]:
        return list(await self.bus.get_event_history(topic=topic))


def _config(tmp_path: Path) -> ModelGatewayForwarderConfig:
    return edge_config(tmp_path).forwarder


# --------------------------------------------------------------------------
# AC2: canonical topic on the local bus, cursor only after the publish
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_moves_after_the_canonical_publish(
    tmp_path: Path,
) -> None:
    envelope, record = command_record()
    cloud = FakeCloud(record)
    cursor_during_publish: list[str | None] = []

    async with _Edge(_config(tmp_path), cloud) as edge:

        async def _handle(_message: ModelEventMessage) -> None:
            cursor_during_publish.append(await edge.cursor.load())

        await edge.bus.subscribe(COMMAND_TOPIC, on_message=_handle, group_id="node")
        await edge.deliver_next()

        (message,) = await edge.published()
        body = json.loads(message.value)
        assert body["envelope_id"] == str(envelope.envelope_id)
        assert body["payload"] == {"prompt": "hello", "tenant_id": TENANT_SLUG}
        assert message.headers.correlation_id == envelope.correlation_id
        assert message.headers.destination == RUNTIME_ID
        assert cursor_during_publish == [None]
        assert await edge.cursor.load() == "1"

    request = cloud.pulls[0]
    assert dict(request.url.params) == {
        "runtime_id": RUNTIME_ID,
        "max_records": "100",
        "wait": "20",
    }


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_crash_before_publish_is_confirmed_redelivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, record = command_record()
    cloud = FakeCloud(record)
    config = _config(tmp_path)

    async with _Edge(config, cloud) as edge:

        async def _die(*_args: object, **_kwargs: object) -> None:
            raise _Crash

        monkeypatch.setattr(edge.local, "publish", _die)
        with pytest.raises(_Crash):
            await edge.deliver_next()
        assert await edge.cursor.load() is None

    async with _Edge(config, cloud) as edge:
        await edge.deliver_next()
        assert len(await edge.published()) == 1
        assert await edge.cursor.load() == "1"
    assert cloud.cursors_seen == [None, None]


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_crash_after_publish_before_marker_redelivers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window between the publish and the cursor: delivered again, nothing lost."""
    _, record = command_record()
    cloud = FakeCloud(record)
    config = _config(tmp_path)

    async with _Edge(config, cloud) as edge:

        async def _die(*_args: object, **_kwargs: object) -> None:
            raise _Crash

        monkeypatch.setattr(edge.markers, "mark_processed", _die)
        with pytest.raises(_Crash):
            await edge.deliver_next()
        assert len(await edge.published()) == 1
        assert await edge.cursor.load() is None

    async with _Edge(config, cloud) as edge:
        await edge.deliver_next()
        assert len(await edge.published()) == 1
        assert await edge.cursor.load() == "1"


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_crash_after_marker_does_not_run_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, record = command_record()
    cloud = FakeCloud(record)
    config = _config(tmp_path)

    async with _Edge(config, cloud) as edge:

        async def _die(_cursor: str) -> None:
            raise _Crash

        monkeypatch.setattr(edge.cursor, "save", _die)
        with pytest.raises(_Crash):
            await edge.deliver_next()

    async with _Edge(config, cloud) as edge:
        await edge.deliver_next()
        assert await edge.published() == []
        assert await edge.cursor.load() == "1"


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_waits_for_every_record_of_the_batch(
    tmp_path: Path,
) -> None:
    cloud = FakeCloud(*(command_record(prompt=p)[1] for p in ("a", "b", "c")))
    async with _Edge(_config(tmp_path), cloud) as edge:
        await edge.deliver_next()
        await edge.deliver_next()
        assert await edge.cursor.load() is None
        await edge.deliver_next()
        assert await edge.cursor.load() == "3"
        assert [
            json.loads(m.value)["payload"]["prompt"] for m in await edge.published()
        ] == [
            "a",
            "b",
            "c",
        ]
        # The next request is what confirms the batch to the cloud.
        assert await edge.source.poll(max_messages=1, timeout_ms=200) == ()
        await asyncio.sleep(0)
    assert cloud.cursors_seen == [None, "3"]


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_failed_publish_returns_the_record_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, record = command_record()
    async with _Edge(_config(tmp_path), FakeCloud(record)) as edge:
        with monkeypatch.context() as patch:

            async def _fail(*_args: object, **_kwargs: object) -> None:
                raise OSError("bus gone")

            patch.setattr(edge.local, "publish", _fail)
            with pytest.raises(OSError, match="bus gone"):
                await edge.deliver_next()
        assert await edge.cursor.load() is None
        await edge.deliver_next()
        assert len(await edge.published()) == 1
        assert await edge.cursor.load() == "1"


@pytest.mark.parametrize(
    "failure",
    [401, 403, 422, 503, httpx.ConnectError("down"), httpx.ReadTimeout("slow")],
    ids=str,
)
@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_survives_a_refused_or_failed_pull(
    tmp_path: Path, failure: int | httpx.HTTPError
) -> None:
    first, second = command_record(prompt="a")[1], command_record(prompt="b")[1]
    cloud = FakeCloud(first)
    async with _Edge(_config(tmp_path), cloud) as edge:
        await edge.deliver_next()
        cloud.commands.append(second)
        cloud.fail_next.append(failure)
        with pytest.raises(InfraUnavailableError) as raised:
            await edge.deliver_next()
        if isinstance(failure, int):
            assert f"{failure} (runtime-not-in-tenant)" in str(raised.value)
        assert await edge.cursor.load() == "1"
        await edge.deliver_next()
        assert len(await edge.published()) == 2
        assert await edge.cursor.load() == "2"


@pytest.mark.parametrize("field", ["event_id", "value", "headers", "topic"])
@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_holds_when_a_record_is_not_what_its_id_names(
    tmp_path: Path, field: str
) -> None:
    _, record = command_record()
    tampered: dict[str, object] = {
        "event_id": "0" * 64,
        "value": "eyJ4IjoxfQ==",
        "headers": {"message-id": "other"},
        "topic": RESPONSE_TOPIC,
    }
    cloud = FakeCloud({**record, field: tampered[field]})
    async with _Edge(_config(tmp_path), cloud) as edge:
        with pytest.raises(InfraUnavailableError, match="event_id does not match"):
            await edge.deliver_next()
        assert await edge.cursor.load() is None
        assert await edge.published() == []


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_is_stored_when_only_others_records_passed(
    tmp_path: Path,
) -> None:
    """An empty page with a new cursor moves on, or a busy tenant never advances."""

    async def _answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"records": [], "next_cursor": "page-2"})

    cloud = FakeCloud(answer=_answer)
    async with _Edge(_config(tmp_path), cloud) as edge:
        assert await edge.source.poll(max_messages=1, timeout_ms=5_000) == ()
        assert await edge.cursor.load() == "page-2"


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_long_poll_is_one_request(
    tmp_path: Path,
) -> None:
    """Loop polls shorter than the cloud's wait collect one open request."""
    _, record = command_record()
    release = asyncio.Event()
    requests: list[httpx.Request] = []

    async def _answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        await release.wait()
        return httpx.Response(200, json={"records": [record], "next_cursor": "1"})

    cloud = FakeCloud(answer=_answer)
    async with _Edge(_config(tmp_path), cloud) as edge:
        for _ in range(3):
            assert await edge.source.poll(max_messages=1, timeout_ms=20) == ()
        release.set()
        assert len(await edge.source.poll(max_messages=1, timeout_ms=5_000)) == 1
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_slow_node_runs_the_command_once(
    tmp_path: Path,
) -> None:
    """The delivery watchdog may cancel a wait longer than its window; the command
    the node is already working on is joined on redelivery, never started again."""
    _, record = command_record()
    started = asyncio.Event()
    finish = asyncio.Event()
    runs: list[str] = []

    async with _Edge(_config(tmp_path), FakeCloud(record)) as edge:

        async def _slow(message: ModelEventMessage) -> None:
            runs.append(message.topic)
            started.set()
            await finish.wait()

        await edge.bus.subscribe(COMMAND_TOPIC, on_message=_slow, group_id="node")
        waiting = asyncio.create_task(edge.deliver_next())
        await asyncio.wait_for(started.wait(), 5)
        waiting.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await waiting
        assert await edge.cursor.load() is None

        again = asyncio.create_task(edge.deliver_next())
        await asyncio.sleep(0.05)
        finish.set()
        await asyncio.wait_for(again, 5)
        assert runs == [COMMAND_TOPIC]
        assert await edge.cursor.load() == "1"


@pytest.mark.asyncio
async def test_gateway_https_inbound_cursor_credential_is_required_at_registration(
    tmp_path: Path,
) -> None:
    async def _none(_reference: str) -> str | None:
        return None

    with pytest.raises(ValueError, match=r"gateway\.cloud\.https\.machine_credential"):
        await NodeGatewayDelivery.supply_https_inbound(
            ModelONEXContainer(), _config(tmp_path), resolve_secret=_none
        )


# --------------------------------------------------------------------------
# AC3: another tenant's record or an undeclared topic is refused by name
# --------------------------------------------------------------------------


def _foreign_tenant() -> dict[str, object]:
    return command_record(tenant_id=uuid4())[1]


def _foreign_topic() -> dict[str, object]:
    return command_record(topic=f"tenant-someone-else.{COMMAND_TOPIC}")[1]


def _undeclared_topic() -> dict[str, object]:
    return command_record(topic="onex.cmd.omnibase-infra.not-declared.v1")[1]


def _not_an_envelope() -> dict[str, object]:
    return wire_record(COMMAND_TOPIC, b'{"prompt": "bare"}')


@pytest.mark.parametrize(
    ("make_record", "error_type", "reason"),
    [
        (
            _foreign_tenant,
            "GatewayRecordRefusedError",
            "envelope tenant_id does not match attached tenant",
        ),
        (
            _foreign_topic,
            "GatewayRecordRefusedError",
            "wire_topic does not match attached tenant prefix",
        ),
        (
            _undeclared_topic,
            "GatewayRecordRefusedError",
            "canonical_topic is not declared for inbound mirroring",
        ),
        (_not_an_envelope, "ValidationError", ""),
    ],
)
@pytest.mark.asyncio
async def test_gateway_https_inbound_refuses_by_name_and_carries_on(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    make_record: Callable[[], dict[str, object]],
    error_type: str,
    reason: str,
) -> None:
    good, good_record = command_record(prompt="mine")
    cloud = FakeCloud(make_record(), good_record)
    handled: list[bytes] = []

    async def _handle(message: ModelEventMessage) -> None:
        handled.append(message.value)

    async with _Edge(_config(tmp_path), cloud) as edge:
        await edge.bus.subscribe(COMMAND_TOPIC, on_message=_handle, group_id="node")
        with caplog.at_level(logging.ERROR):
            await edge.deliver_next()
        assert handled == []
        history = await edge.bus.get_event_history()
        # Only the quarantine note exists: which record, and why; never its content.
        assert [message.topic for message in history] == [_DLQ_TOPIC]
        note = json.loads(history[0].value)
        assert note["error_type"] == error_type
        assert reason in note["error_message"]
        assert b"hello" not in history[0].value
        assert "quarantined direction=inbound" in caplog.text

        await edge.deliver_next()
        assert [json.loads(value)["envelope_id"] for value in handled] == [
            str(good.envelope_id)
        ]
        assert await edge.cursor.load() == "2"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"https_ingest_set": None}, "requires mirror_topics and https_ingest"),
        (
            {
                "canary": {
                    "topic": "onex.evt.omnibase-infra.gateway-canary.v1",
                    "cadence_seconds": 30,
                    "produce_deadline_seconds": 8,
                    "readback_deadline_seconds": 12,
                }
            },
            "https_inbound replaces the cloud broker",
        ),
        ({"https_inbound": {"max_batch_records": 1}}, "must name https_inbound_set"),
        ({"runtime_id": ""}, "runtime_id"),
    ],
)
def test_gateway_https_inbound_refuses_a_config_that_needs_a_cloud_broker(
    tmp_path: Path, overrides: dict[str, object], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        edge_config(tmp_path, **overrides)


def test_gateway_https_inbound_refuses_a_pull_route_on_another_host(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="one entrance"):
        edge_config(tmp_path, pull_url="https://elsewhere.example.test/v1/pull")

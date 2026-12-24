# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-22811: a refused projection record's DLQ envelope names the record it came from.

A redrive reads a refused record again from where the consumer read it, so the
envelope has to say where that was. The refusal replayed here is the recorded
unknown-tenant one (OMN-23024). Driven through the real seam -- a ``ModelEventMessage`` handed to
``_make_event_bus_callback`` for a frozen ``MessageDispatchEngine`` -- the
published dead-letter envelope must carry ``source_topic``,
``source_partition`` and ``source_offset``. Dispatched directly, with no
delivery behind it, the envelope carries none of the three keys.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_infra.enums.enum_infra_transport_type import EnumInfraTransportType
from omnibase_infra.enums.enum_message_category import EnumMessageCategory
from omnibase_infra.event_bus.models.model_event_headers import ModelEventHeaders
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.event_bus.models.model_publish_receipt import ModelPublishReceipt
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    ProjectionDispatchSinks,
    _make_event_bus_callback,
    _make_projection_dispatch_callback,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from tests.helpers.application_db_topology import (
    configure_projection_dsns,
    projection_database_target,
)

_PATCH_BUILD_ADAPTER = (
    "omnibase_infra.runtime.auto_wiring.handler_wiring._build_projection_db_adapter"
)
_PATCH_ENVIRON_GET = "omnibase_infra.runtime.auto_wiring.handler_wiring.os.environ.get"
_TEST_DSN = "postgresql://user:***REDACTED***@host:5432/omnidash_analytics"

#: The live topic and tenant of the wedged record on the dev runtime.
_TOPIC = "onex.evt.omnimarket.delegate-skill-completed.v1"
_UNKNOWN_TENANT = "99ffb290-5fdc-4b8a-9c6b-e70239214928"
#: The refusal text as the runtime logged it, 2026-11-07.
_LIVE_REFUSAL = (
    f"OMN-22478: tenant_registry_mirror holds no row for '{_UNKNOWN_TENANT}' and "
    "the event is 6862s old, past the 20s catch-up window, so it was not waited "
    "for: a mint in flight when it was produced has landed by now."
)

_RESOLUTION_MODULE = "omnimarket.projection.tenant_registry_resolution"

#: The dead-letter topic the delegation writer's contract declares.
_DLQ_TOPIC = "onex.dlq.omnimarket.projection-delegation-malformed.v1"

#: The wired engine dispatches the consumed topic to exactly one dispatcher.
_ROUTE_PATTERN = _TOPIC
_DISPATCHER_ID = "omn22811-projection-dispatcher"

#: The delivery coordinates the consumer hands the seam for the wedged record.
_SOURCE_PARTITION = 2
_SOURCE_OFFSET = 4242


@pytest.fixture(autouse=True)
def _configured_projection_dsns(monkeypatch: pytest.MonkeyPatch) -> None:
    configure_projection_dsns(monkeypatch, url=_TEST_DSN)


def _stand_in(name: str, module: str, base: type[Exception] = ValueError) -> type:
    """A class that reports ``module``/``name`` the way the real one does."""
    return type(name, (base,), {"__module__": module})


#: Stands in for omnimarket's real ``TenantRegistryResolutionError(ValueError)``.
TenantRegistryResolutionError = _stand_in(
    "TenantRegistryResolutionError", _RESOLUTION_MODULE
)


class _UnknownTenantHandler:
    """Raises what the delegation writer raised for the recorded event."""

    def __init__(self) -> None:
        self.calls = 0

    def handle(self, input_data: dict[str, object]) -> dict[str, object]:
        self.calls += 1
        raise TenantRegistryResolutionError(_LIVE_REFUSAL)


def _receipt(topic: str) -> ModelPublishReceipt:
    return ModelPublishReceipt(
        topic=topic,
        partition=0,
        offset=1,
        cluster="test-cluster",
        produced_at=datetime.now(UTC),
        transport=EnumInfraTransportType.INMEMORY,
    )


class _AcceptingBus:
    def __init__(self) -> None:
        self.published: list[tuple[str, object, bytes]] = []

    async def publish(
        self, topic: str, key: object, value: bytes
    ) -> ModelPublishReceipt:
        self.published.append((topic, key, value))
        return _receipt(topic)


def _recorded_envelope() -> MagicMock:
    """The recorded delegate-skill-completed event for the unknown tenant."""
    envelope = MagicMock()
    envelope.topic = _TOPIC
    envelope.payload = {
        "tenant_id": _UNKNOWN_TENANT,
        "skill": "delegate-skill",
        "status": "completed",
    }
    envelope.correlation_id = "d2fddb35-a014-4068-bc40-4c57330c6b58"
    return envelope


async def _replay(handler: object, bus: object) -> object:
    callback = _make_projection_dispatch_callback(
        handler,
        # The write target is irrelevant to the classification under test; this
        # is the declared target the sibling poison tests dispatch against.
        projection_database_target(
            "session_replay_snapshots", schema="omninode_internal"
        ),
        (_TOPIC,),
        sinks=ProjectionDispatchSinks(event_bus=bus, dlq_topics=(_DLQ_TOPIC,)),
    )
    with patch(_PATCH_ENVIRON_GET, return_value=_TEST_DSN):
        with patch(_PATCH_BUILD_ADAPTER, return_value=MagicMock()):
            return await callback(_recorded_envelope())


def _wired_engine(dispatcher: object) -> MessageDispatchEngine:
    """A frozen engine routing the consumed topic to the single dispatcher."""
    engine = MessageDispatchEngine()
    engine.register_dispatcher(
        dispatcher_id=_DISPATCHER_ID,
        dispatcher=dispatcher,
        category=EnumMessageCategory.EVENT,
        message_types=None,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id=f"{_DISPATCHER_ID}-route",
            topic_pattern=_ROUTE_PATTERN,
            message_category=EnumMessageCategory.EVENT,
            dispatcher_id=_DISPATCHER_ID,
        )
    )
    engine.freeze()
    return engine


async def _replay_via_event_bus(handler: object, bus: object) -> object:
    """Deliver the recorded payload through the real event-bus callback seam."""
    dispatcher = _make_projection_dispatch_callback(
        handler,
        # The write target is irrelevant to the classification under test; this
        # is the declared target the sibling poison tests dispatch against.
        projection_database_target(
            "session_replay_snapshots", schema="omninode_internal"
        ),
        (_TOPIC,),
        sinks=ProjectionDispatchSinks(event_bus=bus, dlq_topics=(_DLQ_TOPIC,)),
    )
    callback = _make_event_bus_callback(
        _TOPIC,
        _wired_engine(dispatcher),
        event_bus=bus,
        allowed_dispatcher_ids={_DISPATCHER_ID},
    )
    message = ModelEventMessage(
        topic=_TOPIC,
        key=None,
        headers=ModelEventHeaders(
            timestamp=datetime(2026, 11, 7, 17, 45, 7, tzinfo=UTC),
            source="test-omn22811",
            event_type="delegate-skill-completed",
        ),
        partition=_SOURCE_PARTITION,
        offset=str(_SOURCE_OFFSET),
        value=json.dumps(_recorded_envelope().payload).encode("utf-8"),
    )
    with patch(_PATCH_ENVIRON_GET, return_value=_TEST_DSN):
        with patch(_PATCH_BUILD_ADAPTER, return_value=MagicMock()):
            return await callback(message)


# ---------------------------------------------------------------------------
# OMN-22811: the dead-letter envelope names the record it was consumed from.
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dlq_envelope_of_refused_record_carries_source_record() -> None:
    """Through the real seam, quarantine names topic, partition and offset."""
    handler = _UnknownTenantHandler()
    bus = _AcceptingBus()

    await _replay_via_event_bus(handler, bus)

    assert handler.calls == 1, "the handler ran once; nothing retried it"
    assert len(bus.published) == 1, "exactly one dead-letter record"
    assert bus.published[0][0] == _DLQ_TOPIC

    body = json.loads(bus.published[0][2].decode("utf-8", "replace"))
    assert body["source_topic"] == _TOPIC
    assert body["source_partition"] == _SOURCE_PARTITION
    assert body["source_offset"] == _SOURCE_OFFSET


@pytest.mark.integration
@pytest.mark.asyncio
async def test_direct_dispatch_without_delivery_publishes_no_source_keys() -> None:
    """No delivery behind the dispatch, no coordinates: none of the three keys."""
    bus = _AcceptingBus()

    await _replay(_UnknownTenantHandler(), bus)

    assert len(bus.published) == 1, "exactly one dead-letter record"
    body = json.loads(bus.published[0][2].decode("utf-8", "replace"))
    assert "source_topic" not in body
    assert "source_partition" not in body
    assert "source_offset" not in body

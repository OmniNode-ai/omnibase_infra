# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A started bus restarts an idle listener at the stored idle bound (OMN-19355).

The unit tests call the watchdog sweep directly with a replaced clock. This one
uses the surface a runtime uses: ``start`` reads the stored bound,
``subscribe`` starts the watchdog, and real time passes. The Kafka clients are
substituted at the aiokafka seam, because a poll that never returns is a client
state no broker action produces on demand.
"""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Mapping, Sequence
from typing import Any
from unittest.mock import AsyncMock

import pytest
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
)
from tests.conftest import make_test_node_identity
from tests.integration.event_bus.test_consume_loop_survival_integration import (
    RECORDS,
    TOPIC,
    _FakeKafkaConsumer,
    _record,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_SOURCE_MODULE = "omnimarket.handlers.overlay_store.declared_source"
_IDLE_SECONDS = 1.0


class _Store:
    """A settings store that holds only the idle bound record."""

    async def read_current(self, overlay_id: str) -> Mapping[str, object] | None:
        if overlay_id != "runtime_consumer_idle_bound":
            return None
        return {"document": {"idle_seconds": _IDLE_SECONDS}}


class _SeekableConsumer(_FakeKafkaConsumer):
    """Delivers from its fetch position, so a seek back redelivers.

    A slow dispatch ends the serial batch early and seeks back to the records
    it did not run; a consumer that hands each record out once would lose them.
    """

    async def getmany(
        self,
        *partitions: TopicPartition,
        timeout_ms: int = 0,
        max_records: int | None = None,
    ) -> Mapping[TopicPartition, Sequence[Any]]:
        self._pending = [_record(n) for n in range(self._position, RECORDS)]
        return await super().getmany(
            *partitions, timeout_ms=timeout_ms, max_records=max_records
        )


class _WedgingConsumer(_SeekableConsumer):
    """The first instance's poll never returns; a replacement delivers."""

    async def getmany(
        self,
        *partitions: TopicPartition,
        timeout_ms: int = 0,
        max_records: int | None = None,
    ) -> Mapping[TopicPartition, Sequence[Any]]:
        if self is _FakeKafkaConsumer.instances[0]:
            self.polls += 1
            await asyncio.Event().wait()
        return await super().getmany(
            *partitions, timeout_ms=timeout_ms, max_records=max_records
        )


async def _started_bus(
    monkeypatch: pytest.MonkeyPatch, consumer: type[_FakeKafkaConsumer]
) -> EventBusKafka:
    source = types.ModuleType(_SOURCE_MODULE)
    vars(source)["resolve_declared_overlay_store"] = lambda environ, **_: _Store()
    monkeypatch.setitem(sys.modules, _SOURCE_MODULE, source)
    monkeypatch.setenv("ONEX_SETTINGS_STORE_KIND", "store_fake")
    producer = AsyncMock()
    producer._closed = False
    module = "omnibase_infra.event_bus.event_bus_kafka"
    monkeypatch.setattr(f"{module}.AIOKafkaProducer", lambda *_, **__: producer)
    monkeypatch.setattr(f"{module}.AIOKafkaConsumer", consumer)
    _FakeKafkaConsumer.instances = []
    _FakeKafkaConsumer.fail_first_poll = False
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="localhost:19092",
            environment="test",
            consumer_poll_timeout_ms=100,
            consumer_rejoin_cooldown_seconds=0.0,
            consume_task_watchdog_interval_seconds=0.05,
        )
    )
    await bus.start()
    # The poll-interval bound is far beyond this test's waits, so only the
    # stored idle bound can restart a listener within them.
    assert bus.config.effective_consume_task_parked_after_seconds > 60.0
    return bus


async def test_an_idle_listener_with_a_wedged_poll_is_restarted_and_delivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = await _started_bus(monkeypatch, _WedgingConsumer)
    received: list[ModelEventMessage] = []
    delivered = asyncio.Event()

    async def handler(message: ModelEventMessage) -> None:
        received.append(message)
        if len(received) >= RECORDS:
            delivered.set()

    await bus.subscribe(TOPIC, make_test_node_identity("omn19355-idle"), handler)
    try:
        await asyncio.wait_for(delivered.wait(), timeout=15.0)
        wedged, replacement = _FakeKafkaConsumer.instances[:2]
        assert wedged.stopped
        assert replacement.group_id == wedged.group_id
        assert EnumConsumerStallReason.CONSUME_TASK_PARKED in [
            event.reason for event in bus.consumer_rejoin_events()
        ]
    finally:
        await bus.close()


async def test_a_listener_with_a_handler_past_the_idle_bound_is_not_restarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = await _started_bus(monkeypatch, _SeekableConsumer)
    received: list[ModelEventMessage] = []
    delivered = asyncio.Event()

    async def handler(message: ModelEventMessage) -> None:
        if not received:
            await asyncio.sleep(_IDLE_SECONDS * 2.5)
        received.append(message)
        if len(received) >= RECORDS:
            delivered.set()

    await bus.subscribe(TOPIC, make_test_node_identity("omn19355-busy"), handler)
    try:
        await asyncio.wait_for(delivered.wait(), timeout=15.0)
        assert bus.consumer_rejoin_events() == ()
        assert len(_FakeKafkaConsumer.instances) == 1
    finally:
        await bus.close()

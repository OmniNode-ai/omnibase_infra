# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260 AC6: a record that kills its reader is bounded across processes.

A dispatch whose process dies leaves no in-memory count, so the next process
reads the same record again, for ever. The count is kept in the committed
offset's metadata, which outlives the process. These tests drive the real serial
batch path against a fake broker that keeps committed offsets between bus
instances; a "death" is the broker ignoring every later commit of that process.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.consumer.group_coordinator import GroupCoordinator
from aiokafka.structs import OffsetAndMetadata, TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

pytestmark = pytest.mark.unit

TOPIC = "omn19260-poison"
GROUP = "test.omnimarket.omn19260.consume.v1"
PARTITION = 0
BASE = 255
TP = TopicPartition(TOPIC, PARTITION)
LIMIT_ENV = "KAFKA_CONSUMER_IN_FLIGHT_DELIVERY_LIMIT"


class _Broker:
    """Committed offsets that outlive any one consumer."""

    def __init__(self) -> None:
        self.committed: OffsetAndMetadata | None = None

    @property
    def offset(self) -> int:
        return BASE if self.committed is None else self.committed.offset


class _Consumer:
    def __init__(self, broker: _Broker) -> None:
        self.broker = broker
        self.dead = False
        self.seeks: list[int] = []
        self._coordinator = self

    async def fetch_committed_offsets(
        self, partitions: list[TopicPartition]
    ) -> dict[TopicPartition, OffsetAndMetadata]:
        stored = self.broker.committed
        return {} if stored is None else {TP: stored}

    async def commit(self, offsets: dict[TopicPartition, Any]) -> None:
        if self.dead:
            return
        for value in offsets.values():
            self.broker.committed = (
                value
                if isinstance(value, OffsetAndMetadata)
                else OffsetAndMetadata(value, "")
            )

    def seek(self, topic_partition: TopicPartition, offset: int) -> None:
        self.seeks.append(offset)


def _msg(offset: int) -> MagicMock:
    msg = MagicMock()
    msg.topic = TOPIC
    msg.partition = PARTITION
    msg.offset = offset
    msg.key = b"omn19260"
    msg.value = b'{"payload": "poison"}'
    msg.headers = ()
    return msg


def _config(monkeypatch: pytest.MonkeyPatch) -> ModelKafkaEventBusConfig:
    monkeypatch.setenv(LIMIT_ENV, "2")
    return ModelKafkaEventBusConfig(
        bootstrap_servers="localhost:9092",
        environment="dev",
        dead_letter_topic="dlq-events",
        consumer_dispatch_withhold_after_seconds=0.02,
        consumer_shutdown_drain_seconds=0.05,
        consumer_shutdown_cancel_grace_seconds=0.2,
    ).apply_environment_overrides()


def _producer(sent: list[tuple[str, bytes]], *, fail: bool = False) -> AsyncMock:
    producer = AsyncMock()
    producer._closed = False

    async def _send(topic: str, **kwargs: Any) -> asyncio.Future[Any]:
        if fail:
            raise ConnectionError("dlq unavailable")
        sent.append((topic, kwargs["value"]))
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
        return future

    producer.send = AsyncMock(side_effect=_send)
    producer.send_and_wait = AsyncMock(side_effect=_send)
    return producer


class _Process:
    """One bus instance with one subscriber whose behaviour the test chooses."""

    def __init__(
        self,
        broker: _Broker,
        config: ModelKafkaEventBusConfig,
        *,
        handler: str = "hang",
        dlq_fails: bool = False,
    ) -> None:
        self.consumer = _Consumer(broker)
        self.broker = broker
        self.sent: list[tuple[str, bytes]] = []
        self.dispatched: list[int] = []
        self.handler = handler
        self.config = config
        self.dlq_fails = dlq_fails
        self.task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        with patch(
            "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
            return_value=_producer(self.sent, fail=self.dlq_fails),
        ):
            self.bus = EventBusKafka(config=self.config)
            await self.bus.start()

        async def _callback(_message: Any) -> None:
            self.dispatched.append(self.broker.offset)
            if self.handler == "hang":
                await asyncio.sleep(60)
            elif self.handler == "slow":
                await asyncio.sleep(0.1)

        self.bus._subscribers[TOPIC] = [(GROUP, "omn19260-sub", _callback)]
        self.task = asyncio.create_task(
            self.bus._process_serial_batch(
                {TP: [_msg(self.broker.offset)]},
                topic=TOPIC,
                group_id=GROUP,
                correlation_id=uuid4(),
                consumer=cast("AIOKafkaConsumer", self.consumer),
            )
        )
        await asyncio.wait({self.task}, timeout=0.3)

    async def die(self) -> None:
        self.consumer.dead = True
        assert self.task is not None
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        await self.bus.close()


@pytest.mark.asyncio
async def test_third_start_at_a_limit_of_two_does_not_dispatch_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    for _ in range(2):
        process = _Process(broker, config)
        await process.start()
        assert process.dispatched == [BASE]
        await process.die()

    third = _Process(broker, config)
    await third.start()

    assert third.dispatched == [], "the record was dispatched a third time"
    assert broker.offset == BASE + 1
    assert broker.committed is not None and broker.committed.metadata == ""
    [(topic, value)] = [sent for sent in third.sent if sent[0] == "dlq-events"]
    assert topic == "dlq-events"
    assert json.loads(value)["failure_class"] == "in_flight_delivery_exhausted"
    await third.die()


@pytest.mark.asyncio
async def test_unconfirmed_dead_letter_keeps_the_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    for _ in range(2):
        process = _Process(broker, config)
        await process.start()
        await process.die()

    third = _Process(broker, config, dlq_fails=True)
    await third.start()
    assert third.task is not None
    await asyncio.wait({third.task}, timeout=5)

    assert third.dispatched == []
    assert broker.offset == BASE
    assert BASE in third.consumer.seeks
    await third.die()


@pytest.mark.asyncio
async def test_a_record_that_returns_clears_the_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    first = _Process(broker, config)
    await first.start()
    await first.die()
    assert broker.committed is not None and broker.committed.metadata

    second = _Process(broker, config, handler="slow")
    await second.start()

    assert broker.committed == OffsetAndMetadata(BASE + 1, "")
    await second.die()


@pytest.mark.asyncio
async def test_a_clean_stop_does_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    for _ in range(3):
        process = _Process(broker, config)
        await process.start()
        assert process.dispatched == [BASE]
        assert process.task is not None
        process.task.cancel()
        await asyncio.gather(process.task, return_exceptions=True)
        await process.bus.close()

    assert broker.committed == OffsetAndMetadata(BASE, "")


@pytest.mark.asyncio
async def test_count_is_restored_as_soon_as_close_begins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    process = _Process(broker, config)
    await process.start()
    assert broker.committed is not None and broker.committed.metadata

    closing = asyncio.create_task(process.bus.close())
    await asyncio.sleep(0.01)  # inside the drain window, dispatch still running

    assert broker.committed == OffsetAndMetadata(BASE, "")
    await closing
    assert process.task is not None
    process.task.cancel()
    await asyncio.gather(process.task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_fast_record_is_never_marked(monkeypatch: pytest.MonkeyPatch) -> None:
    broker, config = _Broker(), _config(monkeypatch)
    process = _Process(broker, config, handler="fast")
    await process.start()

    assert broker.committed == OffsetAndMetadata(BASE + 1, "")
    await process.die()


def test_aiokafka_still_exposes_committed_metadata_read() -> None:
    """``AIOKafkaConsumer.committed`` drops the metadata; the coordinator keeps it."""
    assert callable(GroupCoordinator.fetch_committed_offsets)


def test_default_limit_is_three() -> None:
    assert ModelKafkaEventBusConfig().consumer_in_flight_delivery_limit == 3

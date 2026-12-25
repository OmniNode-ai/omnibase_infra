# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109 AC3: a stop waits for the runs in flight up to the stored bound.

Measured 2026-12-23T19:00Z to 12-24T19:08Z: 46 delegations ended
``runtime_shutdown``, each cut by the fixed 10 s drain after a pod replacement,
while their run time at the cut was 10 to 231 s. The bound now comes from the
settings store record ``runtime_shutdown_drain``. While the stop waits, a new
command is left uncommitted for the next consumer, and the follow-on records of a
run in flight are still taken, because a delegation run is several hops on the bus
and could not finish otherwise.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)

pytestmark = pytest.mark.unit

RUN_TOPIC = "omn27109-run"
STEP_TOPIC = "omn27109-step"
SHUTDOWN_RECORD_TOPIC = "omn27109-shutdown-record"


class _Store:
    """The settings store, holding at most one record of the drain setting."""

    def __init__(self, document: Mapping[str, object] | None) -> None:
        self._document = document
        self.asked: list[str] = []

    async def write_version(self, record: Mapping[str, object]) -> bool:
        raise AssertionError("the stop never writes a setting")

    async def read_current(self, overlay_id: str) -> Mapping[str, object] | None:
        self.asked.append(overlay_id)
        if self._document is None:
            return None
        return {"overlay_id": overlay_id, "document": dict(self._document)}


class _Consumer:
    """One partition of one topic; records can be added while the loop runs."""

    def __init__(self, topic: str) -> None:
        self.partition = TopicPartition(topic, 0)
        self.queue: list[Any] = []
        self.commits: list[int] = []
        self.paused_flag = False

    async def getmany(self, *_: Any, **__: Any) -> dict[TopicPartition, list[Any]]:
        if self.paused_flag or not self.queue:
            await asyncio.sleep(0.01)
            return {}
        batch, self.queue = self.queue[:1], self.queue[1:]
        return {self.partition: batch}

    def assignment(self) -> set[TopicPartition]:
        return {self.partition}

    def pause(self, *_: TopicPartition) -> None:
        self.paused_flag = True

    def seek(self, *_: Any) -> None:
        """The fetch position is not asserted here."""

    async def commit(self, offsets: dict[TopicPartition, int]) -> None:
        self.commits.extend(int(getattr(v, "offset", v)) for v in offsets.values())

    async def stop(self) -> None:
        """Nothing to close."""


def _msg(topic: str, offset: int, correlation_id: UUID) -> MagicMock:
    msg = MagicMock()
    msg.topic = topic
    msg.partition = 0
    msg.offset = offset
    msg.key = None
    msg.value = b'{"payload": "ok"}'
    msg.headers = [("correlation_id", str(correlation_id).encode())]
    return msg


def _producer(published: list[str]) -> AsyncMock:
    producer = AsyncMock()
    producer._closed = False

    async def _send(topic: str, **_: Any) -> asyncio.Future[Any]:
        published.append(topic)
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
        return future

    producer.send = AsyncMock(side_effect=_send)
    return producer


async def _bus_with_stored_bound(drain_seconds: float) -> EventBusKafka:
    """A started bus whose config bound is short and whose stored bound rules."""
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="localhost:9092",
            environment="dev",
            dead_letter_topic="dlq-events",
            consumer_shutdown_drain_seconds=0.05,
            consumer_shutdown_cancel_grace_seconds=1.0,
        )
    )
    store = _Store({"drain_seconds": drain_seconds})
    stored = functools.partial(ModelShutdownDrainSetting.read, store=store)
    with patch.object(ModelShutdownDrainSetting, "read", stored):
        await bus.start()
    assert store.asked == ["runtime_shutdown_drain"]
    assert bus.config.consumer_shutdown_drain_seconds == drain_seconds
    return bus


def _subscribe(
    bus: EventBusKafka, consumer: _Consumer, handler: Any
) -> asyncio.Task[None]:
    topic = consumer.partition.topic
    group = f"test.{topic}"
    bus._group_consumers[(topic, group)] = consumer
    bus.declare_consume_concurrency(
        topic=topic, group_id=group, max_in_flight_records=4
    )
    bus._subscribers[topic].append((group, f"sub.{topic}", handler))
    task = asyncio.create_task(bus._consume_loop(topic, group, uuid4()))
    bus._group_consumer_tasks[(topic, group)] = task
    return task


@pytest.mark.asyncio
async def test_shutdown_drain_reads_settings_and_waits_for_the_run_in_flight() -> None:
    """A run past the config bound ends by itself, with its later hop taken."""
    published: list[str] = []
    run_id, new_id = uuid4(), uuid4()
    step_done = asyncio.Event()
    started: list[UUID] = []
    finished: list[UUID] = []
    runs = _Consumer(RUN_TOPIC)
    steps = _Consumer(STEP_TOPIC)

    async def _run(message: Any) -> None:
        started.append(message.headers.correlation_id)
        await step_done.wait()
        finished.append(message.headers.correlation_id)

    async def _step(_message: Any) -> None:
        step_done.set()

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(published),
    ):
        bus = await _bus_with_stored_bound(5.0)
        _subscribe(bus, runs, _run)
        _subscribe(bus, steps, _step)
        runs.queue.append(_msg(RUN_TOPIC, 10, run_id))
        await asyncio.sleep(0.1)
        closing = asyncio.create_task(bus.close())
        await asyncio.sleep(0.2)
        assert not closing.done(), "the stop did not wait for the run in flight"
        runs.queue.append(_msg(RUN_TOPIC, 11, new_id))
        await asyncio.sleep(0.2)
        steps.queue.append(_msg(STEP_TOPIC, 20, run_id))
        await asyncio.wait_for(closing, timeout=3.0)

    assert finished == [run_id]
    assert started == [run_id], "a new command was taken while the stop waited"
    assert max(runs.commits) == 11, "the new command must stay uncommitted"


@pytest.mark.asyncio
async def test_shutdown_drain_reads_settings_and_ends_a_run_at_the_bound() -> None:
    """A run still running at the stored bound publishes its shutdown record."""
    published: list[str] = []
    runs = _Consumer(RUN_TOPIC)

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(published),
    ):
        bus = await _bus_with_stored_bound(0.3)

        async def _run(_message: Any) -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                await bus.publish(SHUTDOWN_RECORD_TOPIC, None, b"runtime_shutdown")

        _subscribe(bus, runs, _run)
        runs.queue.append(_msg(RUN_TOPIC, 10, uuid4()))
        await asyncio.sleep(0.1)
        loop = asyncio.get_running_loop()
        stopped_at = loop.time()
        await bus.drain_for_stop()
        waited = loop.time() - stopped_at
        assert published == [SHUTDOWN_RECORD_TOPIC], (
            "the run must be ended by the drain itself, while its handlers are up"
        )
        await bus.close()

    assert 0.25 <= waited < 3.0
    assert max(runs.commits) == 11


@pytest.mark.asyncio
async def test_shutdown_drain_reads_settings_keeps_config_without_a_record() -> None:
    assert await ModelShutdownDrainSetting.read(store=_Store(None)) is None
    assert await ModelShutdownDrainSetting.read(environ={}) is None


@pytest.mark.asyncio
async def test_shutdown_drain_reads_settings_when_the_bus_starts() -> None:
    """The runtime's bus reads the record itself, once, as it starts."""
    stored = ModelShutdownDrainSetting(drain_seconds=42.0)
    with (
        patch(
            "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
            return_value=_producer([]),
        ),
        patch.object(
            ModelShutdownDrainSetting, "read", AsyncMock(return_value=stored)
        ) as read,
    ):
        bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers="localhost:9092",
                environment="dev",
                dead_letter_topic="dlq-events",
            )
        )
        await bus.start()
        await bus.start()
        await bus.close()

    assert read.await_count == 1
    assert bus.config.consumer_shutdown_drain_seconds == 42.0


class _UnansweringStore(_Store):
    """A declared store whose client raises its own error type."""

    async def read_current(self, overlay_id: str) -> Mapping[str, object] | None:
        raise _StoreClientError("no answer")


class _StoreClientError(Exception):
    """Stands for a client error that is no OSError, RuntimeError or ValueError."""


@pytest.mark.asyncio
async def test_shutdown_drain_reads_settings_keeps_config_when_no_store_answers() -> (
    None
):
    assert await ModelShutdownDrainSetting.read(store=_UnansweringStore(None)) is None

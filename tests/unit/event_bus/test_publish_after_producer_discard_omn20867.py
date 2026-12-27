# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A publish must end after its producer was discarded (OMN-20867).

After the message server was away, a client close never resolves the pending
metadata future, so a ``send()`` on a stopped producer never returns. The bus
bounded only the wait for the acknowledgement, and a second rejected publish
discarded whatever producer was current, including one made after the failing
attempt had captured its own. The runtime tick loop sits inside that publish.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from aiokafka.errors import OutOfOrderSequenceNumber

from omnibase_infra.errors import InfraTimeoutError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventHeaders
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.runtime.models import ModelRuntimeSchedulerConfig
from omnibase_infra.runtime.runtime_scheduler import RuntimeScheduler
from omnibase_infra.topics import SUFFIX_RUNTIME_TICK

pytestmark = pytest.mark.unit

BUS_TIMEOUT_SECONDS = 0.3
TOPIC = "onex.evt.omnibase-infra.gateway-attached.v1"


def _acked() -> asyncio.Future[SimpleNamespace]:
    future: asyncio.Future[SimpleNamespace] = asyncio.get_running_loop().create_future()
    future.set_result(SimpleNamespace(topic=TOPIC, partition=0, offset=1))
    return future


class _Producer:
    """A producer whose ``send()`` never returns once it is stopped."""

    def __init__(self, on_send: Callable[[_Producer], None] | None = None) -> None:
        self.stopped = False
        self.sends = 0
        self.pending: list[asyncio.Future[SimpleNamespace]] = []
        self._on_send = on_send

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True

    async def send(
        self, *_args: object, **_kwargs: object
    ) -> asyncio.Future[SimpleNamespace]:
        self.sends += 1
        if self._on_send is not None:
            self._on_send(self)
        await asyncio.sleep(0.05)  # the metadata wait
        if self.stopped:
            await asyncio.Event().wait()
        return _acked()


class _RejectingProducer(_Producer):
    """The first producer: every send is later rejected by sequence number."""

    async def send(
        self, *_args: object, **_kwargs: object
    ) -> asyncio.Future[SimpleNamespace]:
        self.sends += 1
        future: asyncio.Future[SimpleNamespace] = (
            asyncio.get_running_loop().create_future()
        )
        self.pending.append(future)
        return future


class _HangingProducer(_Producer):
    """``send()`` never returns at all."""

    async def send(
        self, *_args: object, **_kwargs: object
    ) -> asyncio.Future[SimpleNamespace]:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


def _bus(first: _Producer, later: Callable[[], _Producer]) -> EventBusKafka:
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="localhost:9092", environment="test"
        )
    )
    for name, value in (
        ("_started", True),
        ("_producer", first),
        ("_new_producer", lambda **_kwargs: later()),
        ("_timeout_seconds", BUS_TIMEOUT_SECONDS),
    ):
        setattr(bus, name, value)
    bus._retry_backoff_base = 0.01
    return bus


def _headers() -> ModelEventHeaders:
    return ModelEventHeaders(
        correlation_id=uuid4(),
        source="test",
        event_type="test.event",
        timestamp=datetime.now(UTC),
    )


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


def _two_rejections() -> tuple[_RejectingProducer, list[_Producer], EventBusKafka]:
    """Two sends on one producer, rejected so the second lands on a newer one."""
    first = _RejectingProducer()
    made: list[_Producer] = []

    def reject_second(producer: _Producer) -> None:
        # The second rejection arrives while the first publish's retry is
        # inside send() on the replacement producer.
        if not first.pending[1].done():
            first.pending[1].set_exception(OutOfOrderSequenceNumber())

    def later() -> _Producer:
        producer = _Producer(on_send=reject_second if not made else None)
        made.append(producer)
        return producer

    return first, made, _bus(first, later)


async def test_send_that_never_returns_ends_within_the_bus_timeout() -> None:
    hung = _HangingProducer()
    bus = _bus(hung, _Producer)
    bus._max_retry_attempts = 0

    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 5):
        with pytest.raises(InfraTimeoutError):
            await bus.publish(TOPIC, None, b"{}", _headers())

    assert hung.stopped
    assert bus._producer is None


async def test_late_rejection_keeps_the_newer_producer() -> None:
    first, made, bus = _two_rejections()

    one = asyncio.create_task(bus.publish(TOPIC, None, b"{}", _headers()))
    await _until(lambda: first.sends == 1)
    two = asyncio.create_task(bus.publish(TOPIC, None, b"{}", _headers()))
    await _until(lambda: first.sends == 2)
    first.pending[0].set_exception(OutOfOrderSequenceNumber())

    async with asyncio.timeout(5):
        await asyncio.gather(one, two)

    assert first.stopped
    assert len(made) == 1
    assert not made[0].stopped


async def test_scheduler_emits_a_later_tick_after_two_rejected_publishes() -> None:
    first, _made, bus = _two_rejections()
    scheduler = RuntimeScheduler(
        config=ModelRuntimeSchedulerConfig(
            tick_interval_ms=100,
            tick_topic=SUFFIX_RUNTIME_TICK,
            max_tick_jitter_ms=0,
            persist_sequence_number=False,
            valkey_host="localhost",
        ),
        event_bus=bus,
    )
    await scheduler.start()
    try:
        await _until(lambda: first.sends == 1)
        other = asyncio.create_task(bus.publish(TOPIC, None, b"{}", _headers()))
        await _until(lambda: first.sends == 2)
        first.pending[0].set_exception(OutOfOrderSequenceNumber())
        rejected_at = datetime.now(UTC)

        async with asyncio.timeout(5):
            await other
            while True:
                last = (await scheduler.get_metrics()).last_tick_at
                if last is not None and last > rejected_at:
                    break
                await asyncio.sleep(0.02)
    finally:
        await scheduler.stop()

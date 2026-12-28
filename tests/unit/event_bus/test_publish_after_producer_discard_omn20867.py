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
import contextlib
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from aiokafka.errors import OutOfOrderSequenceNumber

from omnibase_infra.errors import InfraConnectionError, InfraTimeoutError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventHeaders, ModelPublishReceipt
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


class _SilentProducer(_Producer):
    """``send()`` returns, and the acknowledgement never arrives."""

    async def send(
        self, *_args: object, **_kwargs: object
    ) -> asyncio.Future[SimpleNamespace]:
        self.sends += 1
        return asyncio.get_running_loop().create_future()


class _UnstoppableProducer(_SilentProducer):
    """``stop()`` returns only once the server is back.

    An idempotent aiokafka producer never expires a batch in flight, and
    ``stop()`` flushes before it closes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.server_back = asyncio.Event()
        self.flushed = False

    async def stop(self) -> None:
        self.stopped = True
        await self.server_back.wait()
        self.flushed = True


class _StopFailsProducer(_SilentProducer):
    async def stop(self) -> None:
        self.stopped = True
        raise RuntimeError("stop failed")


class _StopFailsRejectingProducer(_Producer):
    """The send is rejected by sequence number and ``stop()`` raises."""

    async def send(
        self, *_args: object, **_kwargs: object
    ) -> asyncio.Future[SimpleNamespace]:
        self.sends += 1
        raise OutOfOrderSequenceNumber

    async def stop(self) -> None:
        self.stopped = True
        raise RuntimeError("stop failed")


class _NeverStartsProducer(_SilentProducer):
    """A replacement producer whose ``start()`` and ``stop()`` both raise."""

    async def start(self) -> None:
        raise ConnectionError("start failed")

    async def stop(self) -> None:
        raise RuntimeError("stop failed")


class _FailingStartProducer(_Producer):
    """``start()`` raises the given error; ``stop()`` only records the call."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    async def start(self) -> None:
        raise self._error


def _publish(bus: EventBusKafka) -> Coroutine[object, object, ModelPublishReceipt]:
    return bus.publish(TOPIC, None, b"{}", _headers())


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

    await _until(lambda: hung.stopped)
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


async def test_send_never_acknowledged_ends_within_the_bus_timeout() -> None:
    silent = _SilentProducer()
    bus = _bus(silent, _Producer)
    bus._max_retry_attempts = 0

    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 5):
        with pytest.raises(InfraTimeoutError):
            await _publish(bus)


@pytest.mark.parametrize("bus_timeout", [0.4, 2.0])
async def test_the_bound_is_the_bus_timeout(bus_timeout: float) -> None:
    bus = _bus(_HangingProducer(), _Producer)
    bus._max_retry_attempts = 0
    vars(bus)["_timeout_seconds"] = bus_timeout
    loop = asyncio.get_running_loop()
    began = loop.time()

    async with asyncio.timeout(bus_timeout * 5):
        with pytest.raises(InfraTimeoutError):
            await _publish(bus)

    # The loop clock may fire a timer a moment early.
    assert bus_timeout * 0.95 <= loop.time() - began < bus_timeout * 2


async def test_every_retry_is_bounded() -> None:
    first = _SilentProducer()
    made: list[_Producer] = []

    def later() -> _Producer:
        made.append(_SilentProducer())
        return made[-1]

    bus = _bus(first, later)
    bus._max_retry_attempts = 1

    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 6):
        with pytest.raises(InfraTimeoutError):
            await _publish(bus)

    assert [first.sends, *(p.sends for p in made)] == [1, 1]


async def test_late_timeout_keeps_the_newer_producer() -> None:
    first, newer = _SilentProducer(), _Producer()
    bus = _bus(first, _Producer)
    bus._max_retry_attempts = 1
    publish = asyncio.create_task(_publish(bus))
    await _until(lambda: first.sends == 1)
    vars(bus)["_producer"] = newer

    async with asyncio.timeout(5):
        await publish

    assert newer.sends == 1
    assert not newer.stopped
    assert bus._producer is newer


async def test_stop_that_does_not_return_does_not_hold_the_senders() -> None:
    stuck = _UnstoppableProducer()
    bus = _bus(stuck, _Producer)
    bus._max_retry_attempts = 1

    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 5):
        await _publish(bus)  # its own retry, on a new producer
        await _publish(bus)  # and the next sender

    assert stuck.stopped
    stuck.server_back.set()


async def test_cancelled_sender_does_not_leave_the_stopped_producer() -> None:
    stuck = _UnstoppableProducer()
    bus = _bus(stuck, _Producer)
    bus._max_retry_attempts = 1

    # The caller gives up after the bus has started to discard the producer.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(_publish(bus), BUS_TIMEOUT_SECONDS * 1.5)

    assert stuck.stopped
    assert bus._producer is not stuck
    async with asyncio.timeout(5):
        assert (await _publish(bus)).offset == 1
    stuck.server_back.set()


async def test_close_waits_for_a_discarded_producer_no_longer_than_the_bound() -> None:
    stuck = _UnstoppableProducer()
    bus = _bus(stuck, _Producer)
    bus._max_retry_attempts = 0

    # The outer bound ends the test where stop() is awaited by the publish.
    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 15):
        with pytest.raises(InfraTimeoutError):
            await _publish(bus)
        await _until(lambda: stuck.stopped)

        async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 5):
            await bus.close()

    assert not bus._discarded_producer_stops


async def test_close_lets_a_discarded_producer_finish_its_stop() -> None:
    stuck = _UnstoppableProducer()
    bus = _bus(stuck, _Producer)
    bus._max_retry_attempts = 0
    async with asyncio.timeout(BUS_TIMEOUT_SECONDS * 15):
        with pytest.raises(InfraTimeoutError):
            await _publish(bus)
        await _until(lambda: stuck.stopped)
    vars(bus)["_timeout_seconds"] = 5.0  # close() cannot give up during this test

    closing = asyncio.create_task(bus.close())
    await asyncio.sleep(0.1)
    assert not closing.done()
    stuck.server_back.set()
    async with asyncio.timeout(5):
        await closing

    assert stuck.flushed


_FAILED_START = [
    (TimeoutError(), InfraTimeoutError),
    (ConnectionError("start failed"), InfraConnectionError),
]


@pytest.mark.parametrize("error", [error for error, _ in _FAILED_START])
async def test_failed_recreation_stops_its_producer(error: Exception) -> None:
    failing = _FailingStartProducer(error)
    bus = _bus(_Producer(), lambda: failing)
    vars(bus)["_producer"] = None  # as after a discard
    bus._max_retry_attempts = 0

    async with asyncio.timeout(5):
        with pytest.raises(InfraConnectionError):
            await _publish(bus)

    assert failing.stopped
    assert bus._producer is None


@pytest.mark.parametrize(("error", "raised"), _FAILED_START)
async def test_start_that_fails_after_connecting_stops_its_producer(
    error: Exception, raised: type[Exception]
) -> None:
    # A failed connect attempt is stopped by the attempt's own cleanup; the
    # handlers of start() hold a producer only when a later step raises.
    producer = _Producer()
    bus = _bus(_Producer(), lambda: producer)
    vars(bus)["_started"] = False
    vars(bus)["_producer"] = None

    async def reset_fails() -> None:
        raise error

    vars(bus)["_reset_circuit_breaker"] = reset_fails

    async with asyncio.timeout(5):
        with pytest.raises(raised):
            await bus.start()

    assert producer.stopped
    assert bus._producer is None


@pytest.mark.parametrize(
    "producer_type", [_StopFailsProducer, _StopFailsRejectingProducer]
)
async def test_error_from_stop_does_not_reach_the_sender(
    producer_type: type[_Producer],
) -> None:
    failing = producer_type()
    bus = _bus(failing, _Producer)
    bus._max_retry_attempts = 1

    async with asyncio.timeout(5):
        receipt = await _publish(bus)

    assert receipt.offset == 1
    assert failing.stopped
    assert bus._producer is not failing


async def test_producer_that_failed_to_start_is_not_kept() -> None:
    made: list[_Producer] = []

    def later() -> _Producer:
        made.append(_Producer() if made else _NeverStartsProducer())
        return made[-1]

    bus = _bus(_Producer(), later)
    vars(bus)["_producer"] = None  # as after a discard
    bus._max_retry_attempts = 1

    async with asyncio.timeout(5):
        receipt = await _publish(bus)

    assert receipt.offset == 1
    assert bus._producer is made[1]

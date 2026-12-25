# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260: a delivery that ends without a result is never acknowledged.

The bus used to log that retries were available and commit past such a record,
though nothing on it redelivers one. A handler still running when a redeploy's
drain ended lost its message that way, and so did any handler that raised once.

These tests drive the real consume loop, serial and concurrent, and the real
``close()`` against a partition that keeps its records and committed offset
between bus instances and honours ``seek``. The decision is modelled in
``formal/bus_failed_delivery``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.structs import OffsetAndMetadata, TopicPartition

import omnibase_infra.event_bus.event_bus_kafka as bus_module
from omnibase_infra.errors.error_dispatch_deadline import DispatchCancelledError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    BoundaryApplyPublishError,
    BoundaryDlqNotPersistedError,
    BoundaryPublishError,
)

pytestmark = pytest.mark.unit

TOPIC = "omn19260-first-delivery"
GROUP = "test.omnimarket.omn19260.first-delivery.v1"
TP = TopicPartition(TOPIC, 0)
DLQ = "dlq-events"

Handler = Callable[[int, int], Awaitable[None]]
"""Called with a record's offset and which delivery of it this is, from 1."""


class _Partition:
    """One partition of the broker: its records and one group's committed offset."""

    def __init__(self, *offsets: int) -> None:
        self.offsets = list(offsets)
        self.idle_poll_seconds = 0.005
        self.committed = OffsetAndMetadata(offsets[0], "")
        self.delivered: list[int] = []

    @property
    def end(self) -> int:
        return self.offsets[-1] + 1


class _Consumer:
    """An ``AIOKafkaConsumer`` over one partition, starting at its committed offset."""

    def __init__(self, partition: _Partition) -> None:
        self.partition = partition
        self.position_ = partition.committed.offset
        self.seeks: list[int] = []
        self._coordinator = self

    async def getmany(
        self, *_: Any, **__: Any
    ) -> dict[TopicPartition, list[MagicMock]]:
        batch = [o for o in self.partition.offsets if o >= self.position_]
        if not batch:
            await asyncio.sleep(self.partition.idle_poll_seconds)
            return {}
        self.position_ = batch[-1] + 1
        await asyncio.sleep(0)
        return {TP: [_record(offset) for offset in batch]}

    async def fetch_committed_offsets(
        self, _partitions: list[TopicPartition]
    ) -> dict[TopicPartition, OffsetAndMetadata]:
        return {TP: self.partition.committed}

    async def commit(self, offsets: dict[TopicPartition, Any]) -> None:
        for value in offsets.values():
            self.partition.committed = (
                value
                if isinstance(value, OffsetAndMetadata)
                else OffsetAndMetadata(value, "")
            )

    def seek(self, _partition: TopicPartition, offset: int) -> None:
        self.seeks.append(offset)
        self.position_ = offset

    def assignment(self) -> set[TopicPartition]:
        return {TP}

    async def position(self, _partition: TopicPartition) -> int:
        return self.position_

    async def end_offsets(self, _: Any) -> dict[TopicPartition, int]:
        return {TP: self.partition.end}

    async def stop(self) -> None:
        return None


def _record(offset: int) -> MagicMock:
    record = MagicMock()
    record.topic, record.partition, record.offset = TOPIC, 0, offset
    record.key, record.headers = str(offset).encode(), ()
    record.value = b'{"payload": "omn19260"}'
    record.timestamp = 0
    return record


class _Process:
    """One runtime process: a bus with one subscription over the partition."""

    def __init__(
        self,
        partition: _Partition,
        handler: Handler,
        *,
        dlq_fails: bool = False,
        redeliver: bool = True,
        max_in_flight: int = 1,
        limit: int = 3,
        declare: Callable[[EventBusKafka], Awaitable[None]] | None = None,
    ) -> None:
        self.partition, self.handler = partition, handler
        self.declare = declare
        self.dlq_fails, self.redeliver = dlq_fails, redeliver
        self.max_in_flight = max_in_flight
        self.consumer = _Consumer(partition)
        self.dead_letters: list[dict[str, Any]] = []
        self.config = ModelKafkaEventBusConfig(
            bootstrap_servers="localhost:9092",
            environment="dev",
            dead_letter_topic=DLQ,
            consumer_poll_timeout_ms=100,
            consumer_in_flight_delivery_limit=limit,
            consumer_dispatch_withhold_after_seconds=0.02,
            consumer_shutdown_drain_seconds=0.05,
            consumer_shutdown_cancel_grace_seconds=0.5,
        )

    async def __aenter__(self) -> _Process:
        producer = AsyncMock()
        producer._closed = False

        async def _send(topic: str, **kwargs: Any) -> asyncio.Future[Any]:
            if self.dlq_fails:
                raise ConnectionError("dlq unavailable")
            if topic == DLQ:
                self.dead_letters.append(json.loads(kwargs["value"]))
            sent: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
            sent.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
            return sent

        producer.send = AsyncMock(side_effect=_send)
        producer.send_and_wait = AsyncMock(side_effect=_send)
        with patch.object(bus_module, "AIOKafkaProducer", return_value=producer):
            self.bus = EventBusKafka(config=self.config)
            await self.bus.start()

        async def _callback(message: Any) -> None:
            offset = int(message.offset)
            self.partition.delivered.append(offset)
            await self.handler(offset, self.partition.delivered.count(offset))

        if self.max_in_flight > 1:
            self.bus.declare_consume_concurrency(
                topic=TOPIC, group_id=GROUP, max_in_flight_records=self.max_in_flight
            )
        if not self.redeliver:
            self.bus.declare_failed_delivery(
                topic=TOPIC, group_id=GROUP, redeliver=False
            )
        if self.declare is not None:
            await self.declare(self.bus)
        self.bus._subscribers[TOPIC] = [(GROUP, "sub", _callback)]
        self.bus._group_consumers[(TOPIC, GROUP)] = cast(
            "AIOKafkaConsumer", self.consumer
        )
        self.bus._group_consumer_tasks[(TOPIC, GROUP)] = asyncio.create_task(
            self.bus._consume_loop(TOPIC, GROUP, uuid4())
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.bus.close()

    async def until(self, reached: Callable[[], bool]) -> None:
        async with asyncio.timeout(5):
            while not reached():
                await asyncio.sleep(0.005)

    async def until_committed(self, offset: int) -> None:
        await self.until(lambda: self.partition.committed.offset >= offset)


@pytest.fixture(autouse=True)
def _no_rewind_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)


def _fails_first(offset: int, error: Exception) -> Handler:
    async def _handler(seen: int, delivery: int) -> None:
        if seen == offset and delivery == 1:
            raise error

    return _handler


async def _hang(_offset: int, _delivery: int) -> None:
    await asyncio.sleep(60)


async def _return(_offset: int, _delivery: int) -> None:
    return None


_NACKS = [
    pytest.param(
        BoundaryDlqNotPersistedError(TOPIC, "c", ValueError("x")), id="boundary_dlq"
    ),
    pytest.param(
        BoundaryApplyPublishError(TOPIC, "c", ValueError("x")), id="apply_publish"
    ),
    pytest.param(
        BoundaryPublishError("not published"), id="apply_publish_from_state_io"
    ),
    pytest.param(RuntimeError("handler"), id="generic"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_in_flight", [1, 2])
@pytest.mark.parametrize("error", _NACKS)
async def test_first_delivery_failure_is_delivered_again(
    error: Exception, max_in_flight: int
) -> None:
    partition = _Partition(500, 501, 502)
    async with _Process(
        partition, _fails_first(501, error), max_in_flight=max_in_flight
    ) as process:
        await process.until_committed(503)

        assert partition.delivered.count(501) == 2
        assert partition.delivered.count(500) == 1
        assert 501 in process.consumer.seeks
        assert process.dead_letters == []


@pytest.mark.asyncio
@pytest.mark.parametrize("max_in_flight", [1, 2])
async def test_generic_failure_is_dead_lettered_at_the_limit(
    max_in_flight: int,
) -> None:
    async def _always(offset: int, _delivery: int) -> None:
        if offset == 501:
            raise RuntimeError("every time")

    partition = _Partition(500, 501, 502)
    async with _Process(partition, _always, max_in_flight=max_in_flight) as process:
        await process.until_committed(503)

        assert partition.delivered.count(501) == 3
        [letter] = process.dead_letters
        assert str(letter["original_message"]["offset"]) == "501"
        assert letter["failure_class"] == "failed_delivery_exhausted"


@pytest.mark.asyncio
async def test_generic_failure_is_kept_while_the_dead_letter_is_unconfirmed() -> None:
    async def _always(_offset: int, _delivery: int) -> None:
        raise RuntimeError("every time")

    partition = _Partition(500)
    async with _Process(partition, _always, dlq_fails=True) as process:
        await process.until(lambda: len(partition.delivered) >= 5)
        assert partition.committed.offset == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("max_in_flight", [1, 2])
async def test_a_handler_cut_by_a_stop_is_delivered_to_the_next_process(
    max_in_flight: int,
) -> None:
    """The redeploy case: the handler outlasts the drain and is cancelled."""
    partition = _Partition(500)
    async with _Process(partition, _hang, max_in_flight=max_in_flight) as first:
        await first.until(lambda: partition.delivered == [500])
    assert partition.committed.offset == 500, "the record was acknowledged unhandled"
    assert first.dead_letters == []

    async with _Process(partition, _return, max_in_flight=max_in_flight) as second:
        await second.until_committed(501)
    assert partition.delivered == [500, 500]
    assert partition.committed == OffsetAndMetadata(501, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_poll_seconds", [0.005, 2.0], ids=["busy", "idle"])
@pytest.mark.parametrize("max_in_flight", [1, 2])
async def test_a_handler_cut_by_every_stop_is_dead_lettered_at_the_limit(
    max_in_flight: int, idle_poll_seconds: float
) -> None:
    """``idle``: a real broker's poll is still waiting when the drain cuts."""
    partition = _Partition(500)
    partition.idle_poll_seconds = idle_poll_seconds
    for deliveries in (1, 2):
        async with _Process(
            partition, _hang, max_in_flight=max_in_flight, limit=2
        ) as process:
            await process.until(
                lambda count=deliveries: len(partition.delivered) == count
            )
        assert partition.committed.offset == 500

    async with _Process(
        partition, _hang, max_in_flight=max_in_flight, limit=2
    ) as third:
        await third.until_committed(501)
    assert partition.delivered == [500, 500], "the limit of two was passed"
    [letter] = third.dead_letters
    assert letter["failure_class"] == "failed_delivery_exhausted"


@pytest.mark.asyncio
async def test_a_rebalance_that_keeps_a_partition_does_not_run_a_record_twice() -> None:
    """A rejoin refetches from the committed offset, where the record still sits.

    Only the concurrent driver polls while a handler runs, so only it can be
    handed a record it is already running.
    """
    partition = _Partition(500)
    release = asyncio.Event()

    async def _until_released(_offset: int, _delivery: int) -> None:
        await release.wait()

    async with _Process(partition, _until_released, max_in_flight=3) as process:
        await process.until(lambda: partition.delivered == [500])
        process.consumer.position_ = partition.committed.offset  # The rejoin.
        await process.until(lambda: process.consumer.position_ > 500)  # Refetched.
        await asyncio.sleep(0.05)
        assert partition.delivered == [500], "the running record was run again"
        release.set()
        await process.until(lambda: partition.committed.offset == 501)

    assert partition.delivered == [500]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_in_flight", [1, 2])
async def test_a_count_another_replica_stored_is_read_when_the_partition_returns(
    max_in_flight: int,
) -> None:
    """This process read the partition, lost it, and was given it back."""
    partition = _Partition(500)
    async with _Process(
        partition, _return, max_in_flight=max_in_flight, limit=2
    ) as process:
        await process.until_committed(501)
        # Two other replicas were stopped under 501, then it came back here.
        partition.committed = OffsetAndMetadata(501, "onex-stopped:2")
        partition.offsets.append(501)
        await process.until_committed(502)
    assert partition.delivered == [500], "the limit of two was passed"
    [letter] = process.dead_letters
    assert letter["failure_class"] == "failed_delivery_exhausted"


@pytest.mark.asyncio
async def test_a_lower_unfinished_record_keeps_its_offset_when_a_later_one_is_cut() -> (
    None
):
    """Concurrent: 500 returns in the drain, 501 is cut, 502 returned before it."""

    async def _handler(offset: int, _delivery: int) -> None:
        if offset == 501:
            await asyncio.sleep(60)

    partition = _Partition(500, 501, 502)
    async with _Process(partition, _handler, max_in_flight=3) as first:
        await first.until(lambda: len(partition.delivered) == 3)
    assert partition.committed == OffsetAndMetadata(501, "onex-stopped:1")


@pytest.mark.asyncio
@pytest.mark.parametrize("max_in_flight", [1, 2])
async def test_a_declined_redelivery_writes_once_and_leaves_a_dead_letter(
    max_in_flight: int,
) -> None:
    """The handler wrote outside, then was cut: a second run would write again."""
    writes: list[int] = []

    async def _write_then_hang(offset: int, _delivery: int) -> None:
        writes.append(offset)
        await asyncio.sleep(60)

    partition = _Partition(500)
    async with _Process(
        partition, _write_then_hang, redeliver=False, max_in_flight=max_in_flight
    ) as first:
        await first.until(lambda: writes == [500])
    [letter] = first.dead_letters
    assert letter["failure_class"] == "redelivery_declined"

    async with _Process(
        partition, _write_then_hang, redeliver=False, max_in_flight=max_in_flight
    ):
        await asyncio.sleep(0.1)
    assert writes == [500], "the outside write was repeated"
    assert partition.committed.offset == 501


@pytest.mark.asyncio
async def test_a_declined_redelivery_with_no_dead_letter_is_loud_and_not_repeated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    partition = _Partition(500, 501)
    async with _Process(
        partition,
        _fails_first(500, RuntimeError("after the write")),
        redeliver=False,
        dlq_fails=True,
    ) as process:
        await process.until_committed(502)
    assert partition.delivered == [500, 501]
    assert "the record is LOST" in caplog.text


@pytest.mark.asyncio
async def test_a_cancelled_error_outside_a_stop_counts_as_a_failure() -> None:
    async def _cancelled(_offset: int, _delivery: int) -> None:
        raise asyncio.CancelledError

    partition = _Partition(500)
    async with _Process(partition, _cancelled, limit=2) as process:
        await process.until_committed(501)
        assert partition.delivered == [500, 500]
        [letter] = process.dead_letters
        assert letter["error_type"] == DispatchCancelledError.__name__


@pytest.mark.asyncio
async def test_a_record_with_no_coordinate_is_dead_lettered_at_once() -> None:
    """It cannot be fetched again, so it must not be acknowledged with nothing."""
    partition = _Partition(500)
    async with _Process(partition, _return) as process:
        await process.until_committed(501)
        settled = await process.bus._failed_deliveries.settle(
            RuntimeError("handler"),
            await _model(process.bus),
            topic=TOPIC,
            group_id=GROUP,
            subscription_id="sub",
            correlation_id=uuid4(),
            coordinate=None,
            stopping=False,
        )
        assert settled is True
        assert len(process.dead_letters) == 1


async def _model(bus: EventBusKafka) -> Any:
    return bus._kafka_msg_to_model(_record(500), TOPIC)

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27411: a concurrent consumer commits only the partitions it still owns.

Read on the dev broker, 2026-12-11 about 12:45Z. The delegate-skill group
(six partitions) held committed offsets 26 to 44 on partitions 1, 2, 3 and 5
while their log end was 374 to 420. Those four partitions belonged to the
delegation members on h051, h053 and h202, and the h051 member logged
``concurrent_commit_refused`` 5975 times in three hours, each time with::

    offsets={1: 395, 5: 420, 0: 137591, 3: 372}
    error=IllegalStateError: Partition TopicPartition(topic=
    'onex.cmd.omnimarket.delegate-skill.v1', partition=0) is not assigned

A rebalance had moved partitions 0 and 3 to another member. The ledger still
held them, ``advanced()`` returned them on every finish, aiokafka refuses the
whole commit when one partition in it is not assigned, so no commit ever landed
on partitions 1 and 5 either. Every later rebalance handed several hundred old
commands to the next owner from the frozen offset, and the dispatcher refused
them as ``queue_budget_exhausted`` (about 646 in the 12Z hour).

Two properties are pinned here:

1. the concurrent driver's commit carries only partitions in the consumer's
   current assignment, so the owned partitions commit while a revoked one is
   still running;
2. the ledger forgets a partition that is no longer owned and has nothing in
   flight, so a later reassignment starts from the records it is handed again
   and never commits a frontier left over from the earlier ownership.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiokafka.errors import IllegalStateError
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.concurrent_commit_ledger import ConcurrentCommitLedger
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

pytestmark = pytest.mark.unit

TOPIC = "omn27411-delegate-skill"
GROUP = "test.omnimarket.omn27411.consume.v1"


class _RebalancingConsumer:
    """Owns partitions 0 and 1 for the first batch, then only partition 1.

    ``commit`` behaves as aiokafka's does: one partition in the request that is
    not assigned refuses the whole request.
    """

    def __init__(self, batches: list[dict[int, list[int]]]) -> None:
        self._batches = list(batches)
        self._owned: set[int] = {0, 1}
        self.commits: list[dict[int, int]] = []
        self.refusals = 0

    async def getmany(
        self,
        *partitions: TopicPartition,
        timeout_ms: int = 0,
        max_records: int | None = None,
    ) -> dict[TopicPartition, list[Any]]:
        if not self._batches:
            await asyncio.sleep(0.01)
            return {}
        batch = self._batches.pop(0)
        result = {
            TopicPartition(TOPIC, partition): [_msg(partition, o) for o in offsets]
            for partition, offsets in batch.items()
        }
        if not self._batches:
            # The rebalance lands after the last fetch, while its records run.
            self._owned = {1}
        return result

    def assignment(self) -> set[TopicPartition]:
        return {TopicPartition(TOPIC, partition) for partition in self._owned}

    def seek(self, topic_partition: TopicPartition, offset: int) -> None:
        """Not reached: no record asks for a rewind."""

    async def commit(self, offsets: dict[TopicPartition, int]) -> None:
        for topic_partition in offsets:
            if topic_partition.partition not in self._owned:
                self.refusals += 1
                raise IllegalStateError(f"Partition {topic_partition} is not assigned")
        self.commits.append(
            {
                topic_partition.partition: int(getattr(value, "offset", value))
                for topic_partition, value in offsets.items()
            }
        )

    async def stop(self) -> None:
        """Nothing to release."""


def _msg(partition: int, offset: int) -> MagicMock:
    msg = MagicMock()
    msg.topic = TOPIC
    msg.partition = partition
    msg.offset = offset
    msg.key = f"omn27411-{partition}-{offset}".encode()
    msg.value = b'{"payload": "ok"}'
    msg.headers = ()
    return msg


def _config() -> ModelKafkaEventBusConfig:
    return ModelKafkaEventBusConfig(
        bootstrap_servers="localhost:9092",
        environment="dev",
        dead_letter_topic="dlq-events",
    )


def _producer() -> AsyncMock:
    producer = AsyncMock()
    producer.start = AsyncMock()
    producer.stop = AsyncMock()
    producer._closed = False

    async def _send(topic: str, **_: Any) -> asyncio.Future[Any]:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        future.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
        return future

    producer.send = AsyncMock(side_effect=_send)
    producer.send_and_wait = AsyncMock()
    return producer


@pytest.mark.asyncio
async def test_revoked_partition_does_not_block_the_owned_partitions_commit() -> None:
    # First batch: partition 0 finishes but its commit is still owed when the
    # rebalance takes it away (the first record of partition 0 runs long).
    # Second batch: partition 1 only, after the rebalance.
    consumer = _RebalancingConsumer(
        [
            {0: [137590, 137591], 1: [394]},
            {1: [395, 396, 397]},
        ]
    )

    async def _dispatch(*args: Any, record_coordinate: Any = None, **_: Any) -> bool:
        partition, offset = int(record_coordinate[0]), int(record_coordinate[1])
        # Partition 0's records finish only after the rebalance has landed,
        # so their position is never committable by this member.
        await asyncio.sleep(0.15 if partition == 0 else 0.02)
        return True

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()
        consumers: dict[Any, Any] = bus._group_consumers
        consumers[(TOPIC, GROUP)] = consumer
        bus.declare_consume_concurrency(
            topic=TOPIC, group_id=GROUP, max_in_flight_records=8
        )

        async def _subscriber(_message: Any) -> None:
            """Present so the record has a subscriber to reach."""

        bus._subscribers[TOPIC].append((GROUP, "omn27411-subscription", _subscriber))
        with patch.object(bus, "_dispatch_to_subscriber", side_effect=_dispatch):
            task = asyncio.create_task(bus._consume_loop(TOPIC, GROUP, uuid4()))
            bus._group_consumer_tasks[(TOPIC, GROUP)] = task
            await asyncio.sleep(0.6)
            await bus.close()

    committed_partition_1 = [c[1] for c in consumer.commits if 1 in c]
    assert committed_partition_1 and max(committed_partition_1) == 398, (
        "OMN-27411: partition 1 is owned and every record on it finished, yet its "
        f"position never committed (commits={consumer.commits}, refused "
        f"{consumer.refusals} times). A commit that also carries a revoked "
        "partition is refused whole, so the owned partition's offset freezes and "
        "the next owner replays everything after it"
    )
    assert consumer.refusals == 0, (
        f"the driver sent a commit naming a partition it does not own "
        f"{consumer.refusals} times"
    )
    assert all(set(c) <= {1} for c in consumer.commits[-1:]), consumer.commits


def test_ledger_forgets_a_revoked_partition_with_nothing_in_flight() -> None:
    ledger = ConcurrentCommitLedger()
    for offset in (370, 371, 372):
        ledger.dispatched(3, offset)
        ledger.finished(3, offset)
    ledger.dispatched(0, 137591)  # still running when partition 0 is revoked
    ledger.forget_unowned({1})
    assert ledger.position(3) is None, (
        "a revoked partition with nothing in flight is forgotten, so a later "
        "reassignment never commits the frontier of the earlier ownership"
    )
    assert ledger.in_flight(0) == 1, "a record still running keeps its partition"
    ledger.finished(0, 137591)
    ledger.forget_unowned({1})
    assert ledger.position(0) is None

    # Partition 3 comes back and is handed records from an older committed
    # offset: the position follows those records, not the forgotten frontier.
    ledger.dispatched(3, 44)
    assert ledger.position(3) == 44
    ledger.finished(3, 44)
    assert ledger.advanced() == {3: 45}

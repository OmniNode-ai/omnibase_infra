# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23907: a group's start is recorded on every way it is given a partition.

``test_consumer_group_version_bump_redpanda_omn19998.py`` covers one member that
joins alone. These run the other ways on a real broker, each through the public
``subscribe`` of ``EventBusKafka``: a second member joining while the first
records, a partition added to a running group, a consumer rebuilt after a refused
record, and a member that was away while another one consumed. A start that is not
recorded loses what is published while the group is away; one that is recorded
too late moves the group back and runs records twice.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from typing import Any
from unittest.mock import patch

import pytest
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewPartitions
from aiokafka.errors import CommitFailedError
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from tests.helpers.service_env import require_service_env

from .conftest import BUS_TEST_ENVIRONMENT

pytestmark = [pytest.mark.integration, pytest.mark.kafka]

EnsureTopic = Callable[[str, int], Coroutine[None, None, str]]
NewBus = Callable[..., Coroutine[None, None, EventBusKafka]]


@pytest.fixture(autouse=True, scope="module")
def _require_kafka() -> None:
    require_service_env(
        opt_in="KAFKA_INTEGRATION_TESTS",
        endpoint="KAFKA_BOOTSTRAP_SERVERS",
        workflow=".github/workflows/ci.yml (service-integration-suites)",
        service="Kafka/Redpanda",
    )


@pytest.fixture
def bootstrap() -> str:
    return os.environ["KAFKA_BOOTSTRAP_SERVERS"]


@pytest.fixture
async def new_bus(bootstrap: str) -> AsyncGenerator[NewBus, None]:
    """Hand out started buses, one group member each; all are closed afterwards."""
    opened: list[EventBusKafka] = []

    async def make(member: str, *, start_at: str = "latest") -> EventBusKafka:
        bus = EventBusKafka(
            config=ModelKafkaEventBusConfig(
                bootstrap_servers=bootstrap,
                environment=BUS_TEST_ENVIRONMENT,
                group_instance_id=f"{member}-{uuid.uuid4().hex[:6]}",
                auto_offset_reset=start_at,
                session_timeout_ms=6000,
                heartbeat_interval_ms=2000,
                timeout_seconds=30,
            )
        )
        await bus.start()
        opened.append(bus)
        return bus

    yield make
    for bus in opened:
        await bus.close()


def _new_topic() -> str:
    return f"onex.evt.omnimarket.omn23907-join-{uuid.uuid4().hex[:10]}.v1"


async def _publish(bootstrap: str, topic: str, records: list[tuple[int, str]]) -> None:
    producer = AIOKafkaProducer(bootstrap_servers=bootstrap)
    await producer.start()
    try:
        for partition, name in records:
            await producer.send_and_wait(
                topic, b'{"payload": "x"}', key=name.encode(), partition=partition
            )
    finally:
        await producer.stop()


def _collector(into: list[str]) -> Callable[[ModelEventMessage], Awaitable[None]]:
    async def collect(message: ModelEventMessage) -> None:
        assert message.key is not None
        into.append(message.key.decode())

    return collect


async def _until(condition: Callable[[], bool], *, seconds: float = 30) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.05)


async def _bounded(event: asyncio.Event) -> None:
    """Wait for a commit at the join; go on without one, and let the asserts say so."""
    try:
        await asyncio.wait_for(event.wait(), timeout=10)
    except TimeoutError:
        pass


def _consumer(bus: EventBusKafka) -> AIOKafkaConsumer:
    (consumer,) = bus._group_consumers.values()
    return consumer


async def _committed(
    bootstrap: str, topic: str, group: str, partitions: int
) -> dict[int, int | None]:
    """The group's offsets as the broker holds them, read without joining it."""
    reader = AIOKafkaConsumer(
        bootstrap_servers=bootstrap,
        group_id=f"{group}.__t.{topic}",
        enable_auto_commit=False,
    )
    await reader.start()
    try:
        return {
            p: await reader.committed(TopicPartition(topic, p))
            for p in range(partitions)
        }
    finally:
        await reader.stop()


async def _read_after_restart(
    new_bus: NewBus, topic: str, group: str, *, expect: int
) -> list[str]:
    """What the group is handed when one member starts it again."""
    got: list[str] = []
    bus = await new_bus("restart")
    await bus.subscribe(topic, group_id=group, on_message=_collector(got))
    try:
        await _until(lambda: len(got) >= expect, seconds=15)
    except TimeoutError:
        pass
    await asyncio.sleep(2.0)  # a duplicate would arrive here
    return sorted(got)


@pytest.mark.asyncio
async def test_a_second_member_joining_during_the_record_loses_no_partition(
    bootstrap: str, ensure_test_topic: EnsureTopic, new_bus: NewBus
) -> None:
    """The first member's record meets the second one's rebalance."""
    topic, group = await ensure_test_topic(_new_topic(), 4), f"g-{uuid.uuid4().hex[:8]}"
    first, second = await new_bus("first"), await new_bus("second")
    real_commit = AIOKafkaConsumer.commit
    recording = asyncio.Event()
    held = False

    async def commit_during_the_rebalance(self: Any, offsets: Any = None) -> None:
        nonlocal held
        if not held:
            held = True
            before = self.assignment()
            recording.set()
            for _ in range(100):  # the member learns of it at its next heartbeat
                if self.assignment() not in (before, set()):
                    break
                await asyncio.sleep(0.05)
        await real_commit(self, offsets)

    with patch.object(AIOKafkaConsumer, "commit", commit_during_the_rebalance):
        async with asyncio.TaskGroup() as both:
            both.create_task(
                first.subscribe(topic, group_id=group, on_message=_collector([]))
            )
            await _bounded(recording)
            both.create_task(
                second.subscribe(topic, group_id=group, on_message=_collector([]))
            )
        await _until(
            lambda: (
                len(_consumer(first).assignment()) == 2
                and len(_consumer(second).assignment()) == 2
            )
        )
        await asyncio.sleep(1.0)
    await first.close()
    await second.close()

    assert await _committed(bootstrap, topic, group, 4) == {0: 0, 1: 0, 2: 0, 3: 0}
    await _publish(bootstrap, topic, [(p, f"away-{p}") for p in range(4)])
    assert await _read_after_restart(new_bus, topic, group, expect=4) == [
        "away-0",
        "away-1",
        "away-2",
        "away-3",
    ]


@pytest.mark.asyncio
async def test_members_started_together_all_start_and_record_every_partition(
    bootstrap: str, ensure_test_topic: EnsureTopic, new_bus: NewBus
) -> None:
    """Five members of one group, started in one gather, six partitions."""
    topic, group = await ensure_test_topic(_new_topic(), 6), f"g-{uuid.uuid4().hex[:8]}"
    buses = [await new_bus(f"m{n}") for n in range(5)]
    await asyncio.gather(
        *(b.subscribe(topic, group_id=group, on_message=_collector([])) for b in buses)
    )
    await _until(lambda: sum(len(_consumer(b).assignment()) for b in buses) == 6)
    await asyncio.sleep(1.0)
    for bus in buses:
        await bus.close()

    assert await _committed(bootstrap, topic, group, 6) == dict.fromkeys(range(6), 0)


@pytest.mark.asyncio
async def test_a_partition_added_to_a_running_group_is_recorded(
    bootstrap: str, ensure_test_topic: EnsureTopic, new_bus: NewBus
) -> None:
    topic, group = await ensure_test_topic(_new_topic(), 1), f"g-{uuid.uuid4().hex[:8]}"
    bus = await new_bus("only")
    await bus.subscribe(topic, group_id=group, on_message=_collector([]))
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)
    await admin.start()
    try:
        await admin.create_partitions({topic: NewPartitions(total_count=2)})
    finally:
        await admin.close()
    await asyncio.sleep(1.0)
    # The client refreshes its metadata every five minutes; do it now.
    await _consumer(bus)._client.force_metadata_update()
    await _until(lambda: len(_consumer(bus).assignment()) == 2)
    await asyncio.sleep(1.0)
    await bus.close()

    await _publish(bootstrap, topic, [(1, "away-1")])
    assert await _read_after_restart(new_bus, topic, group, expect=1) == ["away-1"]


@pytest.mark.asyncio
async def test_a_rebuilt_consumer_records_what_the_first_one_was_refused(
    bootstrap: str, ensure_test_topic: EnsureTopic, new_bus: NewBus
) -> None:
    """The bus replaces a wedged consumer; the replacement joins for itself."""
    topic, group = await ensure_test_topic(_new_topic(), 1), f"g-{uuid.uuid4().hex[:8]}"
    bus = await new_bus("only")
    with patch.object(AIOKafkaConsumer, "commit", side_effect=CommitFailedError("no")):
        await bus.subscribe(topic, group_id=group, on_message=_collector([]))
    assert await _committed(bootstrap, topic, group, 1) == {0: None}

    task = bus._group_consumer_tasks[(topic, group)]
    task.cancel()
    await asyncio.wait({task})
    await bus._replace_consumer(topic, group, _consumer(bus))

    assert await _committed(bootstrap, topic, group, 1) == {0: 0}


@pytest.mark.asyncio
async def test_a_member_that_was_away_does_not_move_the_group_back(
    bootstrap: str, ensure_test_topic: EnsureTopic, new_bus: NewBus
) -> None:
    """A slow join must not record its old start over what was consumed since.

    The first member is held between resolving its start (0) and recording it.
    Meanwhile a second member is given the partition, runs five records, commits
    5 and goes. Writing 0 after that hands the five records out again.
    """
    topic, group = await ensure_test_topic(_new_topic(), 1), f"g-{uuid.uuid4().hex[:8]}"
    # The assignor gives the one partition to the first member id in sort order.
    slow, other = await new_bus("z-slow"), await new_bus("a-other")
    names = [f"r-{n}" for n in range(5)]
    ran: list[str] = []
    real_commit = AIOKafkaConsumer.commit
    recording, release = asyncio.Event(), asyncio.Event()

    async def hold_the_first_commit(self: Any, offsets: Any = None) -> None:
        if not recording.is_set():
            recording.set()
            await release.wait()
        await real_commit(self, offsets)

    with patch.object(AIOKafkaConsumer, "commit", hold_the_first_commit):
        slow_start = asyncio.create_task(
            slow.subscribe(topic, group_id=group, on_message=_collector(ran))
        )
        await _bounded(recording)
        await other.subscribe(topic, group_id=group, on_message=_collector(ran))
        await _until(lambda: len(_consumer(other).assignment()) == 1)
        await _publish(bootstrap, topic, [(0, name) for name in names])
        await _until(lambda: len(ran) == 5)
        await asyncio.sleep(0.5)
        await other.close()
        # A static member leaves when its session ends; the partition then
        # returns to the slow member, whose old start is still in hand.
        await asyncio.sleep(9.0)
        release.set()
        await slow_start
        await asyncio.sleep(1.0)
    await slow.close()

    assert await _committed(bootstrap, topic, group, 1) == {0: 5}
    assert await _read_after_restart(new_bus, topic, group, expect=1) == []
    assert sorted(ran) == names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_at", "first_start"),
    [("latest", []), ("earliest", ["old-0", "old-1", "old-2"])],
)
async def test_history_is_read_as_the_policy_says_and_never_twice(
    bootstrap: str,
    ensure_test_topic: EnsureTopic,
    new_bus: NewBus,
    start_at: str,
    first_start: list[str],
) -> None:
    """A group with no committed position on a topic that already has records."""
    topic, group = await ensure_test_topic(_new_topic(), 1), f"g-{uuid.uuid4().hex[:8]}"
    await _publish(bootstrap, topic, [(0, f"old-{n}") for n in range(3)])
    got: list[str] = []
    bus = await new_bus("only", start_at=start_at)
    await bus.subscribe(topic, group_id=group, on_message=_collector(got))
    await asyncio.sleep(3.0)
    await bus.close()

    assert got == first_start
    assert await _committed(bootstrap, topic, group, 1) == {0: 3}
    assert await _read_after_restart(new_bus, topic, group, expect=1) == []

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-23907: a group records where it starts on every partition it is given.

A consumer commits only the records it completes, so a partition that carried
none while the group was joined has no committed offset. The next member of the
group, or its version successor, then starts at ``latest`` and never reads what
was published while nothing was joined. The broker runs of the same behaviour
are ``test_consumer_group_version_bump_redpanda_omn19998`` and
``test_join_position_rebalance_redpanda_omn23907``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.errors import (
    CommitFailedError,
    GroupAuthorizationFailedError,
    IllegalStateError,
    KafkaError,
    TopicAuthorizationFailedError,
)
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.consumer_join_positions import ConsumerJoinPositions

pytestmark = pytest.mark.unit

TOPIC = "test-join-position"
P0, P1, P2 = (TopicPartition(TOPIC, n) for n in range(3))


def _consumer(committed: dict[TopicPartition, int | None]) -> MagicMock:
    """A client that calls its listener from ``start``, as aiokafka's join does."""
    consumer = MagicMock(spec=AIOKafkaConsumer)
    consumer.assignment.return_value = set(committed)
    consumer.committed.side_effect = committed.__getitem__
    consumer.position.side_effect = lambda partition: 7 + partition.partition

    async def start() -> None:
        listener = consumer.subscribe.call_args.kwargs["listener"]
        await listener.on_partitions_assigned(set(committed))

    consumer.start.side_effect = start
    return consumer


async def _idle(*args: object) -> None:
    await asyncio.Event().wait()


async def _on_the_bus(
    consumer: MagicMock,
    act: Callable[[EventBusKafka], Coroutine[Any, Any, None]] | None = None,
) -> None:
    bus = EventBusKafka(config=ModelKafkaEventBusConfig())
    bus._started = True
    with (
        patch.object(bus, "_build_consumer", return_value=consumer),
        patch.object(bus, "_consume_loop", side_effect=_idle),
    ):
        try:
            handle = await bus.subscribe(
                TOPIC, group_id="joiner", on_message=AsyncMock()
            )
            if act is not None:
                await act(bus)
            await handle.stop()
        finally:
            await bus.close()


def _positions(consumer: MagicMock, *, bound: float = 5) -> ConsumerJoinPositions:
    return ConsumerJoinPositions(consumer, group_id="joiner", bound_seconds=bound)


@pytest.mark.asyncio
async def test_join_commits_the_start_of_each_uncommitted_partition() -> None:
    """Only the partitions with no commit are written, at the joined position."""
    consumer = _consumer({P0: 3, P1: None, P2: None})

    await _on_the_bus(consumer)

    consumer.commit.assert_awaited_once_with({P1: 8, P2: 9})


@pytest.mark.asyncio
async def test_join_writes_nothing_when_every_partition_is_committed() -> None:
    consumer = _consumer({P0: 3, P1: 0})

    await _on_the_bus(consumer)

    consumer.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_rebuilt_consumer_records_its_own_join() -> None:
    """The replacement of a wedged consumer goes through the same start."""
    consumer = _consumer({P0: None})

    async def rebuild(bus: EventBusKafka) -> None:
        await bus._rebuild_consumer_for_rejoin(TOPIC, "joiner")

    await _on_the_bus(consumer, rebuild)

    assert consumer.commit.await_args_list == [call({P0: 7}), call({P0: 7})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        CommitFailedError("rebalance in progress, or a fenced generation"),
        GroupAuthorizationFailedError("joiner"),
        TopicAuthorizationFailedError(TOPIC),
    ],
)
async def test_a_refused_record_does_not_fail_the_subscription(
    refusal: KafkaError, caplog: pytest.LogCaptureFixture
) -> None:
    """The broker refuses the commit; the consumer still starts, and says so."""
    consumer = _consumer({P0: None})
    consumer.commit.side_effect = refusal

    await _on_the_bus(consumer)

    assert "join_position_not_committed" in caplog.text
    consumer.resume.assert_called_once_with(P0)


@pytest.mark.asyncio
async def test_a_broker_that_never_answers_holds_the_member_for_one_bound(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No heartbeat is sent during the callback, so it must end on its own."""
    consumer = _consumer({P0: None})
    consumer.commit.side_effect = _idle
    positions = _positions(consumer, bound=0.05)

    async with asyncio.timeout(2):
        await positions.on_partitions_assigned({P0})
        await positions.ready()

    assert "error_type=TimeoutError" in caplog.text
    consumer.resume.assert_called_once_with(P0)


@pytest.mark.asyncio
async def test_nothing_is_fetched_until_the_start_is_recorded() -> None:
    """A poll already waiting must not take a record before its start is read."""
    consumer = _consumer({P0: None})

    await _positions(consumer).on_partitions_assigned({P0})

    names = [entry[0] for entry in consumer.method_calls]
    assert names == ["pause", "committed", "position", "commit", "resume"]


@pytest.mark.asyncio
async def test_a_partition_lost_while_starting_does_not_fail_the_start() -> None:
    """Another member joins between the assignment and the read of its position."""
    consumer = _consumer({P0: 1, P1: 1})
    consumer.assignment.side_effect = [{P0, P1}, {P0}, {P0}]
    consumer.position.side_effect = lambda partition: (
        1 if partition == P0 else _raise(IllegalStateError("not assigned"))
    )

    await _positions(consumer).ready()


@pytest.mark.asyncio
async def test_a_position_that_cannot_be_read_still_fails_the_start() -> None:
    consumer = _consumer({P0: 1})
    consumer.position.side_effect = IllegalStateError("not assigned")

    with pytest.raises(IllegalStateError):
        await _positions(consumer).ready()


def _raise(error: Exception) -> int:
    raise error

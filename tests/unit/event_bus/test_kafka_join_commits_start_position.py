# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a group records where it starts on every partition it joins.

A consumer commits only the records it completes, so a partition that carried
none while the group was joined has no committed offset. The next member of the
group, or its version successor, then starts at ``latest`` and never reads what
was published while nothing was joined. Measured on Redpanda by the nightly run
of ``test_consumer_group_version_bump_redpanda_omn19998``: the gap record on the
never-committed partition was lost.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiokafka import AIOKafkaConsumer
from aiokafka.errors import CommitFailedError
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

pytestmark = pytest.mark.unit

TOPIC = "test-join-position"


def _consumer(committed: dict[TopicPartition, int | None]) -> MagicMock:
    consumer = MagicMock(spec=AIOKafkaConsumer)
    consumer.assignment.return_value = set(committed)
    consumer.committed.side_effect = committed.__getitem__
    consumer.position.side_effect = lambda partition: 7 + partition.partition
    return consumer


async def _idle(*args: object) -> None:
    await asyncio.Event().wait()


async def _subscribe_once(consumer: MagicMock) -> None:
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
            await handle.stop()
        finally:
            await bus.close()


@pytest.mark.asyncio
async def test_join_commits_the_start_of_each_uncommitted_partition() -> None:
    """Only the partitions with no commit are written, at the joined position."""
    committed_one = TopicPartition(TOPIC, 0)
    fresh_one = TopicPartition(TOPIC, 1)
    fresh_two = TopicPartition(TOPIC, 2)
    consumer = _consumer({committed_one: 3, fresh_one: None, fresh_two: None})

    await _subscribe_once(consumer)

    consumer.commit.assert_awaited_once_with({fresh_one: 8, fresh_two: 9})


@pytest.mark.asyncio
async def test_join_writes_nothing_when_every_partition_is_committed() -> None:
    consumer = _consumer({TopicPartition(TOPIC, 0): 3, TopicPartition(TOPIC, 1): 0})

    await _subscribe_once(consumer)

    consumer.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refused_join_commit_does_not_fail_the_subscription(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A rebalance can refuse the commit; the consumer still starts, and says so."""
    consumer = _consumer({TopicPartition(TOPIC, 0): None})
    consumer.commit.side_effect = CommitFailedError("rebalance in progress")

    await _subscribe_once(consumer)

    assert "join_position_not_committed" in caplog.text

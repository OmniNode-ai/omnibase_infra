# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Where a joining consumer group starts, resolved and recorded (OMN-19998)."""

from __future__ import annotations

import logging

from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaError
from aiokafka.structs import TopicPartition

__all__ = ["settle_join_positions"]

logger = logging.getLogger(__name__)


async def settle_join_positions(
    consumer: AIOKafkaConsumer, topic: str, group_id: str
) -> None:
    """Resolve every assigned position and commit those the group has no commit for.

    Resolving is what makes a consumer ready: a reset to ``latest`` that happens
    after ``subscribe`` returns skips a record published straight afterwards.

    Records are committed as they complete (OMN-21229), so a partition that
    carried none while the group was joined had no commit, and the next member
    or version successor started it at ``latest``, past everything published
    while nothing was joined. No record has been fetched yet, so committing the
    resolved position skips nothing. A refused commit is logged and does not
    fail the start; a position that cannot be resolved still raises.
    """
    positions: dict[TopicPartition, int] = {}
    for partition in consumer.assignment():
        positions[partition] = await consumer.position(partition)
    try:
        uncommitted = {
            partition: offset
            for partition, offset in positions.items()
            if await consumer.committed(partition) is None
        }
        if uncommitted:
            await consumer.commit(uncommitted)
    except KafkaError as exc:
        logger.warning(
            "join_position_not_committed topic=%s group=%s error_type=%s error=%s "
            "-- records published while this group has no member can be skipped "
            "on its uncommitted partitions (OMN-19998)",
            topic,
            group_id,
            type(exc).__name__,
            exc,
        )

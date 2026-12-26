# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Record where a consumer group starts, each time it is given partitions (OMN-23907).

Records are committed as they complete (OMN-21229), so a partition that carried
none while the group was joined had no committed offset. The next member, or the
group's version successor, then started it at ``latest``, past everything
published while nothing was joined.

The start is recorded from the client's rebalance callback, not once after
``start()``, for two reasons:

* A member is given partitions at its first join, at every rebalance, when the
  topic gains a partition, and again when the bus rebuilds a wedged consumer. The
  callback runs on all four.
* The client joins no other generation while the callback runs, so the offset is
  committed in the generation it was read in. Read outside it, a member that lost
  the partition and got it back could write its old start over what another
  member consumed meanwhile, and the group would run those records twice.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING

from aiokafka import AIOKafkaConsumer, ConsumerRebalanceListener
from aiokafka.errors import IllegalStateError, KafkaError
from aiokafka.structs import TopicPartition

if TYPE_CHECKING:
    from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka

__all__ = ["ConsumerJoinPositions", "start_joined"]

logger = logging.getLogger(__name__)


class ConsumerJoinPositions(ConsumerRebalanceListener):
    """Commits the start of each assigned partition its group has no commit for.

    A partition with a committed offset is never written. A record that cannot be
    made is logged and fails nothing: the consumer runs from the start it
    resolved, as it did before OMN-23907, and the next assignment tries again.
    """

    def __init__(
        self, consumer: AIOKafkaConsumer, *, group_id: str, bound_seconds: float
    ) -> None:
        """``bound_seconds`` is one heartbeat interval: none is sent meanwhile."""
        self._consumer = consumer
        self._group_id = group_id
        self._bound_seconds = bound_seconds
        self._recorded = asyncio.Event()
        self._recorded.set()

    def on_partitions_revoked(self, revoked: AbstractSet[TopicPartition]) -> None:
        """Writes nothing: what completed on these partitions is committed already."""
        logger.debug("join_partitions_revoked group=%s %s", self._group_id, revoked)

    async def on_partitions_assigned(
        self, assigned: AbstractSet[TopicPartition]
    ) -> None:
        """Record the starts, with nothing fetched from these partitions meanwhile.

        The consume loop may already be waiting in a poll. A record it took before
        its partition's position was read here would be committed past unfinished.
        """
        if not assigned:
            return
        self._recorded.clear()
        self._consumer.pause(*assigned)
        try:
            async with asyncio.timeout(self._bound_seconds):
                await self._record(sorted(assigned))
        except (KafkaError, TimeoutError) as exc:
            logger.warning(
                "join_position_not_committed group=%s partitions=%s error_type=%s "
                "error=%s -- records published while this group has no member can "
                "be skipped on its uncommitted partitions (OMN-23907)",
                self._group_id,
                sorted(assigned),
                type(exc).__name__,
                exc,
            )
        finally:
            self._consumer.resume(*assigned)
            self._recorded.set()

    async def _record(self, assigned: list[TopicPartition]) -> None:
        committed = await asyncio.gather(*map(self._consumer.committed, assigned))
        starting = [
            partition
            for partition, offset in zip(assigned, committed, strict=True)
            if offset is None
        ]
        if starting:
            positions = await asyncio.gather(*map(self._consumer.position, starting))
            await self._consumer.commit(dict(zip(starting, positions, strict=True)))

    async def ready(self) -> None:
        """Return once the starts are recorded and every held position is resolved.

        Assignment alone is not readiness: a reset to ``latest`` that happens
        after ``subscribe`` returns skips a record published straight afterwards.
        """
        while True:
            await self._recorded.wait()
            held = self._consumer.assignment()
            try:
                for partition in held:
                    await self._consumer.position(partition)
                return
            except IllegalStateError:
                # Another member joined and took the partition; read what is left.
                if self._consumer.assignment() == held:
                    raise


async def start_joined(
    bus: EventBusKafka, consumer: AIOKafkaConsumer, topic: str, group_id: str
) -> None:
    """Start a consumer the bus built for ``topic``; return when it may be polled."""
    positions = ConsumerJoinPositions(
        consumer,
        group_id=group_id,
        bound_seconds=bus.config.heartbeat_interval_ms / 1000,
    )
    physical = bus.resolve_bus_binding(topic).physical_topic
    consumer.subscribe([physical], listener=positions)
    await consumer.start()
    await positions.ready()

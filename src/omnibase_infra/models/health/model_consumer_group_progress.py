# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One group's backlog reading and whether its commits are moving (OMN-22291, OMN-27361).

Read when a member holds no assignment, where its own fetch position says
nothing. ``committed`` comes from the COORDINATOR, so it answers for partitions
this member does not hold; ``ends`` come from the leaders.

``advanced`` is whether the committed total rose since this tracker's previous
measured reading: the difference between a standby behind a sibling that is
draining the partition (OMN-26316) and a group nobody is taking records from.
"""

from __future__ import annotations

from aiokafka.structs import TopicPartition

from omnibase_infra.protocols.protocol_rejoinable_consumer import (
    ProtocolRejoinableConsumer,
)


class ConsumerGroupProgress:
    """Holds the previous committed total of one group."""

    def __init__(self) -> None:
        self._prior: int | None = None
        self.advanced = False

    def reset(self) -> tuple[int, bool]:
        """Start a reading as unmeasured: a zero nobody measured is not caught up."""
        self.advanced = False
        return 0, False

    async def read(
        self, consumer: ProtocolRejoinableConsumer, topic: str
    ) -> tuple[int, bool]:
        """Return ``(backlog, measured)`` and set ``advanced`` from the commits."""
        partitions = consumer.partitions_for_topic(topic)
        tps = [TopicPartition(topic, p) for p in sorted(partitions or ())]
        ends = await consumer.end_offsets(tps)
        committed = {tp: await consumer.committed(tp) for tp in tps}
        backlog = sum(max(0, int(ends[tp]) - int(committed[tp] or 0)) for tp in tps)
        total = sum(int(committed[tp] or 0) for tp in tps)
        measured = partitions is not None
        prior, self._prior = self._prior, total if measured else None
        self.advanced = measured and prior is not None and total > prior
        return backlog, measured


__all__ = ["ConsumerGroupProgress"]

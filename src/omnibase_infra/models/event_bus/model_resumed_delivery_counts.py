# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The persisted delivery counts of a concurrently consumed subscription (OMN-19260).

Several records of a partition run at once, but only one sits at the committed
offset, so only that one can carry a count. A fetch from the committed offset
returns it first, so the count is read for each fetched batch's first record, as
the serial loop reads it. Reading it once per process is not enough: a partition
can leave for another replica and come back with a higher count. On the way out,
after the drain, the count goes to the lowest record that is not settled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.models.event_bus.model_in_flight_delivery_count import (
    ModelInFlightDeliveryCount,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from aiokafka import AIOKafkaConsumer

    from omnibase_infra.event_bus.concurrent_commit_ledger import (
        ConcurrentCommitLedger,
    )

__all__ = ["ModelResumedDeliveryCounts"]


class ModelResumedDeliveryCounts:
    """The stored counts this subscription has read, by partition and offset."""

    def __init__(self) -> None:
        # Only a record that carries a count, or whose count could not be read,
        # is kept: an absent record counts from zero.
        self._stored: dict[tuple[int, int], ModelInFlightDeliveryCount] = {}
        self._topic = ""

    async def read(
        self, consumer: AIOKafkaConsumer, topic: str, partition: int, offset: int
    ) -> ModelInFlightDeliveryCount:
        """The count of a fetched batch's first record, read from the broker."""
        count = ModelInFlightDeliveryCount(consumer, topic, partition, offset, set())
        await count.read(True)
        self._topic = topic
        if count.count == 0:
            self._stored.pop((partition, offset), None)
        else:
            self._stored[(partition, offset)] = count
        return count

    def keep_owned(self, owned: set[int]) -> None:
        """Drop partitions a rebalance took."""
        for key in [key for key in self._stored if key[0] not in owned]:
            del self._stored[key]

    async def count_cut(
        self,
        consumer: AIOKafkaConsumer,
        rewinds: dict[int, int],
        ledger: ConcurrentCommitLedger,
        was_cut: Callable[[int, int], bool],
    ) -> None:
        """Store, beside each committed offset, that a stop cut its record."""
        for partition, offset in rewinds.items():
            # A lower unfinished record keeps the committed offset below this one.
            at_commit = offset == ledger.position(partition, rewind_floor=offset)
            if not at_commit or not was_cut(partition, offset):
                continue
            stored = self._stored.get((partition, offset))
            if stored is None:
                cut = ModelInFlightDeliveryCount(
                    consumer, self._topic, partition, offset, set()
                )
                cut.count = 0
            else:
                cut = stored.moved_to(consumer, offset)
            await cut.count_cut()

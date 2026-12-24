# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The persisted delivery counts of a concurrently consumed subscription (OMN-19260).

Several records of a partition run at once, but only one sits at the committed
offset, so only that one can carry a count. On the way in it is the first record
the driver dispatched on the partition. On the way out, after the drain, it is
the lowest record that is not settled.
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
    """The first record dispatched on each partition, with its stored count."""

    def __init__(self) -> None:
        self._first: dict[int, ModelInFlightDeliveryCount] = {}

    async def first(
        self, consumer: AIOKafkaConsumer, topic: str, partition: int, offset: int
    ) -> ModelInFlightDeliveryCount | None:
        """This record's count when it is the partition's first, else ``None``."""
        if partition in self._first:
            return None
        count = ModelInFlightDeliveryCount(consumer, topic, partition, offset, set())
        self._first[partition] = count
        await count.read(True)
        return count

    def forget(self, partition: int) -> None:
        """Read the count again: this record will be fetched again."""
        self._first.pop(partition, None)

    def keep_owned(self, owned: set[int]) -> None:
        """Drop partitions a rebalance took; a count is read again if one returns."""
        for lost in set(self._first) - owned:
            del self._first[lost]

    async def count_cut(
        self,
        consumer: AIOKafkaConsumer,
        rewinds: dict[int, int],
        ledger: ConcurrentCommitLedger,
        was_cut: Callable[[int, int], bool],
    ) -> None:
        """Store, beside each committed offset, that a stop cut its record."""
        for partition, offset in rewinds.items():
            first = self._first.get(partition)
            # A lower unfinished record keeps the committed offset below this one.
            at_commit = offset == ledger.position(partition, rewind_floor=offset)
            if first is not None and at_commit and was_cut(partition, offset):
                await first.moved_to(consumer, offset).count_cut()

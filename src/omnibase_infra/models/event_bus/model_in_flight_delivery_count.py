# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How often a record's process ended while its dispatch ran (OMN-19260).

A process that dies under a dispatch keeps no in-memory count, so the next one
reads the same record again, for ever. The count is kept in the metadata of the
committed offset, which the broker holds across processes: the record's own
offset is committed, so nothing is skipped, with ``<prefix><count>`` beside it.
Any later commit with empty metadata, as a completed record makes, clears it.

A clean stop that cancels the dispatch is counted the same way, or a record that
always outlasts the drain would come back after every redeploy, for ever. Its
count carries its own prefix while no process has died under the record, because
such a record is safe to replay and one that ends its process is not.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING

from aiokafka.structs import OffsetAndMetadata, TopicPartition

from omnibase_infra.enums.enum_dlq_failure_class import EnumDlqFailureClass

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer

    from omnibase_infra.models.event_bus.model_serial_batch_withhold import (
        ModelSerialBatchWithhold,
    )

__all__ = ["ModelInFlightDeliveryCount"]

logger = logging.getLogger(__name__)

_METADATA_PREFIX = "onex-in-flight:"
_STOPPED_PREFIX = "onex-stopped:"


class ModelInFlightDeliveryCount:
    """One serially dispatched record's commits, and its persisted count.

    ``count`` is ``None`` until :meth:`read` succeeds. An unread count is never
    written, so a failed read cannot overwrite a higher stored one.

    Used as an async context manager around the dispatch. On leaving it, a
    started mark is kept in order behind the caller's own commit when
    ``advanced`` is set, counted when ``cut`` is set, and is otherwise taken
    back: the process survived.
    """

    def __init__(
        self,
        consumer: AIOKafkaConsumer,
        topic: str,
        partition: int,
        offset: int,
        marked: set[ModelInFlightDeliveryCount],
    ) -> None:
        self._consumer = consumer
        self._partition = TopicPartition(topic, partition)
        self._offset = offset
        self._marked = marked
        self._mark: asyncio.Task[None] | None = None
        self._prefix = _STOPPED_PREFIX
        self.count: int | None = None
        self.advanced = False
        self.cut = False

    async def read(self, first_in_batch: bool) -> None:
        """Load the count stored against this record's offset.

        Only a fetched batch's first record can carry one: every later record
        follows one this process committed with no count.
        ``AIOKafkaConsumer.committed`` returns the offset alone, so the
        metadata is read through the consumer's group coordinator.
        """
        if not first_in_batch:
            self.count = 0
            return
        try:
            stored = (
                await self._consumer._coordinator.fetch_committed_offsets(
                    [self._partition]
                )
            ).get(self._partition)
            text = (
                stored.metadata
                if stored is not None and stored.offset == self._offset
                else ""
            )
            for prefix in (_METADATA_PREFIX, _STOPPED_PREFIX):
                if text.startswith(prefix):
                    self._prefix, self.count = prefix, int(text.removeprefix(prefix))
                    return
            self.count = 0
        except Exception:
            logger.exception(
                "in_flight_count_unreadable topic=%s partition=%s offset=%s -- "
                "this delivery is not counted (OMN-19260)",
                self._partition.topic,
                self._partition.partition,
                self._offset,
            )

    def exhausted(self, limit: int) -> str:
        """Why this record must not be dispatched again, or an empty string."""
        if self.count is None or self.count < limit:
            return ""
        reason = (
            f"the consumer process ended or stopped {self.count} times while dispatching "
            f"{self._partition.topic} partition {self._partition.partition} "
            f"offset {self._offset} (limit {limit})"
        )
        logger.error("in_flight_delivery_exhausted %s (OMN-19260)", reason)
        return reason

    def moved_to(
        self, consumer: AIOKafkaConsumer, offset: int
    ) -> ModelInFlightDeliveryCount:
        """This partition's count at ``offset``: its own there, zero elsewhere."""
        moved = ModelInFlightDeliveryCount(
            consumer, self._partition.topic, self._partition.partition, offset, set()
        )
        if offset == self._offset:
            moved.count, moved._prefix = self.count, self._prefix
        else:
            moved.count = 0
        return moved

    @property
    def failure_class(self) -> EnumDlqFailureClass:
        """The dead letter class of an exhausted record."""
        if self._prefix == _STOPPED_PREFIX:
            return EnumDlqFailureClass.FAILED_DELIVERY_EXHAUSTED
        return EnumDlqFailureClass.IN_FLIGHT_DELIVERY_EXHAUSTED

    def on_slow(
        self, withhold: ModelSerialBatchWithhold, stopping: Callable[[], bool]
    ) -> None:
        """Pin the fetch position and commit this delivery as in flight."""
        withhold.engage()
        if stopping() or self.count is None or self._mark is not None:
            return
        self._mark = asyncio.ensure_future(
            self._commit_count(self.count + 1, _METADATA_PREFIX)
        )
        self._marked.add(self)

    async def restore(self) -> None:
        """Take this delivery back out: the process survived it, or is stopping."""
        if self._mark is None or self.count is None:
            return
        await self._mark
        await self._commit_count(self.count, self._prefix)

    async def count_cut(self) -> None:
        """Commit that a clean stop ended this delivery before it finished."""
        if self.count is None:
            return
        if self._mark is not None:
            await self._mark
        await self._commit_count(self.count + 1, self._prefix)

    async def __aenter__(self) -> ModelInFlightDeliveryCount:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._marked.discard(self)
        if exc_type is None and self.advanced:
            if self._mark is not None:
                await self._mark
            return
        if exc_type is None and self.cut:
            await self.count_cut()
            return
        await self.restore()

    async def complete(self) -> None:
        """Commit just past this settled record, clearing its count (OMN-21229).

        Called only after the record returned or was quarantined, never for one
        that raised, was cancelled or asked for a rewind, so the committed
        offset is never past an unfinished record. A refused commit (a
        rebalance revoked the partition) is logged and the next settled record
        commits a higher position; delivery stays at-least-once.
        """
        try:
            await self._consumer.commit({self._partition: self._offset + 1})
        except Exception:
            # Any failure to commit is a redelivery at worst, never a lost
            # record, and the record has already completed: it must not end
            # the batch or the loop.
            logger.exception(
                "serial_commit_refused partition=%s offset=%s -- the record is "
                "redelivered at worst (OMN-21229)",
                self._partition.partition,
                self._offset,
            )

    async def _commit_count(self, count: int, prefix: str) -> None:
        metadata = f"{prefix}{count}" if count else ""
        try:
            await self._consumer.commit(
                {self._partition: OffsetAndMetadata(self._offset, metadata)}
            )
        except Exception:
            logger.exception(
                "in_flight_count_commit_refused topic=%s partition=%s offset=%s "
                "count=%s (OMN-19260)",
                self._partition.topic,
                self._partition.partition,
                self._offset,
                count,
            )

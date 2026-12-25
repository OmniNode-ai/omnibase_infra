# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the bus does with a delivery that raised or was cancelled (OMN-19260).

The bus used to log that retries were available and move the offset past such a
record. Nothing on the bus redelivers a record whose offset has moved past it, so
the record was lost: every handler still running when a redeploy's drain ended
lost its message. Now one of three things happens, and the offset moves only on
the last two:

* the record is delivered again. A stop that ended the handler leaves it to the
  next process, which reads the count kept with the committed offset
  (``ModelInFlightDeliveryCount``);
* at the limit of failures in this process, or when its headers arrive exhausted,
  it is dead-lettered;
* a node whose contract declines another delivery (``failed_delivery.redeliver:
  false``, or no block and no ``descriptor.idempotent: true``) has it
  dead-lettered on the first failure, with the contract's reason.

The decision is modelled in ``formal/bus_failed_delivery``.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import TYPE_CHECKING
from uuid import UUID

from omnibase_infra.enums.enum_dlq_failure_class import EnumDlqFailureClass
from omnibase_infra.errors.error_dispatch_deadline import DispatchCancelledError

if TYPE_CHECKING:
    from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
    from omnibase_infra.event_bus.models import ModelEventMessage

__all__ = ["ModelFailedDeliverySettler"]

logger = logging.getLogger(__name__)

RecordKey = tuple[str, int, int, str]
"""Topic, partition, offset and subscription of one record's delivery."""


class ModelFailedDeliverySettler:
    """One bus's failed deliveries: their counts and what becomes of each.

    The counts end with the process. The least recently touched record is
    forgotten past ``capacity``, which gives it its full budget again: that delays
    a dead letter and never causes an early one.
    """

    def __init__(self, bus: EventBusKafka, *, limit: int, capacity: int) -> None:
        self._bus = bus
        self._limit = limit
        self._capacity = capacity
        self._failures: OrderedDict[RecordKey, int] = OrderedDict()
        self._declined: dict[tuple[str, str], str] = {}
        self._stated: set[tuple[str, str]] = set()
        self._unstated: dict[tuple[str, str], int] = {}
        self._cut: set[tuple[str, str, int, int]] = set()

    def declare(
        self, topic: str, group_id: str, *, redeliver: bool, reason: str = ""
    ) -> None:
        """Record a subscription's declaration, replacing an earlier one."""
        self._stated.add((topic, group_id))
        if redeliver:
            self._declined.pop((topic, group_id), None)
        else:
            self._declined[(topic, group_id)] = reason

    def unstated_redeliveries(self) -> dict[tuple[str, str], int]:
        """Repeats decided per (topic, group) that stated no answer (OMN-28337)."""
        return dict(self._unstated)

    def _count_unstated(self, topic: str, group_id: str) -> None:
        """Count a repeat nobody stated as safe; warn on the first. Decides nothing."""
        pair = (topic, group_id)
        if pair in self._stated:
            return
        self._unstated[pair] = self._unstated.get(pair, 0) + 1
        if self._unstated[pair] == 1:
            logger.warning(
                "failed_delivery_unstated topic=%s group=%s -- a failed record is "
                "delivered again and this subscription never said whether a second "
                "run is safe (OMN-28337)",
                topic,
                group_id,
            )

    def was_cut(self, topic: str, group_id: str, partition: int, offset: int) -> bool:
        """Whether a stop of this process ended the record's handler.

        Only such a record counts one more stop beside its committed offset. One
        that waits for another reason (its projection write is withheld, its dead
        letter was not confirmed) has its own bound, and a redeploy must not use
        that up.
        """
        return (topic, group_id, partition, offset) in self._cut

    def clear(self, key: RecordKey) -> None:
        """Forget a record that was handled or dead-lettered."""
        self._failures.pop(key, None)

    def _count(self, key: RecordKey) -> int:
        self._failures[key] = self._failures.get(key, 0) + 1
        self._failures.move_to_end(key)
        while len(self._failures) > self._capacity:
            self._failures.popitem(last=False)
        return self._failures[key]

    async def settle(
        self,
        failure: Exception,
        message: ModelEventMessage,
        *,
        topic: str,
        group_id: str,
        subscription_id: str,
        correlation_id: UUID,
        coordinate: tuple[int, int] | None,
        stopping: bool,
    ) -> bool:
        """Decide one failed delivery; ``True`` when the offset may move past it.

        An unconfirmed dead letter keeps the offset (OMN-15232), except for a
        node that declines redelivery: its record is given up with an error line,
        since holding the offset would run the handler again.
        """
        redelivers = (topic, group_id) not in self._declined
        exhausted = message.headers.retry_count >= message.headers.max_retries
        cancelled = stopping and isinstance(failure, DispatchCancelledError)
        context = {
            "topic": topic,
            "group_id": group_id,
            "subscription_id": subscription_id,
            "correlation_id": str(correlation_id),
            "error_type": type(failure).__name__,
        }
        if redelivers and coordinate is not None:
            failures = self._count((topic, *coordinate, subscription_id))
            if cancelled or (failures < self._limit and not exhausted):
                if stopping:
                    self._cut.add((topic, group_id, *coordinate))
                self._count_unstated(topic, group_id)
                logger.warning(
                    "failed_delivery_redelivered topic=%s record=%s error_type=%s "
                    "failures=%d limit=%d by=%s -- the offset stays at this "
                    "record (OMN-19260)",
                    topic,
                    coordinate,
                    type(failure).__name__,
                    failures,
                    self._limit,
                    "the next process" if stopping else "this process",
                    extra=context,
                )
                return False

        failure_class: EnumDlqFailureClass | None = None
        if not redelivers:
            failure_class = EnumDlqFailureClass.REDELIVERY_DECLINED
        elif not exhausted:
            failure_class = EnumDlqFailureClass.FAILED_DELIVERY_EXHAUSTED
        # OMN-15232: only an explicit ``False`` counts as a confirmed
        # non-persist; duck-typed hosts returning ``None`` keep prior behavior.
        reason = self._declined.get((topic, group_id), "")
        persisted = await self._bus._publish_to_dlq(
            original_topic=topic,
            failed_message=message,
            error=failure,
            correlation_id=correlation_id,
            consumer_group=group_id,
            failure_class=failure_class,
            reason_prefix=f"redelivery declined: {reason}; handler error: "
            if reason
            else "",
        )
        if persisted is not False:
            if coordinate is not None:
                self.clear((topic, *coordinate, subscription_id))
            return True
        logger.error(
            "dlq_publish_not_persisted topic=%s subscription_id=%s "
            "correlation_id=%s error_type=%s -- the dead letter was NOT "
            "confirmed; %s (OMN-15232)",
            topic,
            subscription_id,
            str(correlation_id),
            type(failure).__name__,
            "offset will be rewound instead of advancing"
            if redelivers
            else "this node declines redelivery, so the record is LOST",
            extra=context,
        )
        return not redelivers

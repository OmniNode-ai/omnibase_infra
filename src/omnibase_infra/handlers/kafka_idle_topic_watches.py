# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which contract topics a live demand watch still waits on (OMN-21629).

The boot subscription demand split (OMN-18087) defers a contract whose topics
hold no record to that topic's first record. Until then its topics are absent
from the live bus registry by design, so the runtime health monitor must not
count its projection as unattached. This module is the one place that answers
"which topics are still waiting".

Each live watch owns its own set, so two sources never clear one another's
topics. A watch's set leaves the registry when the watch ends for any reason
(stop, a cancelled or dead watch task, every topic arrived), so a stopped or
dead watch masks nothing, and a start that failed is judged by the live
registry from then on and is still reported.

This is a registry, not an ONEX handler: it defines no ``handler_type`` or
``handler_category``, so the module name does not carry the ``handler_`` prefix
(the same arrangement as ``kafka_permanent_failure``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer
    from aiokafka.structs import ConsumerRecord, TopicPartition

logger = logging.getLogger(__name__)

_WATCHES: list[set[str]] = []


def idle_watched_topics() -> frozenset[str]:
    """Contract topics some live watch in this process still awaits a record on."""
    return frozenset().union(*_WATCHES)


class IdleTopicWatch:
    """The topics one demand watch has not yet seen a first record on."""

    def __init__(self, topics: Iterable[str]) -> None:
        self._topics = set(topics)
        _WATCHES.append(self._topics)

    async def start(
        self, topic: str, on_first_record: Callable[[str], Awaitable[None]]
    ) -> None:
        """Run the topic's start, then let the live registry decide about it.

        The topic leaves the idle set after the start has run, whether or not it
        raised, so a started contract is never read as unattached before it is
        wired and a start that failed is reported.
        """
        try:
            await on_first_record(topic)
        finally:
            self._topics.discard(topic)

    def release(self) -> None:
        """The watch ended; none of its topics is idle any more. Idempotent."""
        _WATCHES[:] = [watch for watch in _WATCHES if watch is not self._topics]


async def nothing_to_stop() -> None:
    """The stop of a demand split that left no watch running."""
    return


WAKE_RETRY_BACKOFF_SECONDS = 5.0
WAKE_RETRY_BACKOFF_CAP_SECONDS = 60.0


async def _start_one(
    start: Callable[[str], Awaitable[bool | None]], topic: str
) -> bool:
    """Run one topic's start; False only when the start answered that it did not wake.

    A start that returns nothing counts as done, as it always did; one that raises is
    logged and also counts as done, so a start that is not built to be run twice is
    never run twice.
    """
    try:
        return await start(topic) is not False
    except Exception:  # boundary: one topic's start never ends the watch
        logger.exception("Demand start failed for topic %s (OMN-18087)", topic)
        return True


async def watch_for_first_records(
    consumer: AIOKafkaConsumer,
    watched: list[TopicPartition],
    on_first_physical_record: Callable[[str], Awaitable[bool | None]],
    poll_timeout_ms: int,
) -> None:
    """Start each watched topic on its first record; end when none is left.

    A start that answers ``False`` did not wake its consumer. The topic is not given
    up: its partitions go back to the record that asked for the start and the watch
    reads it again after a backoff that doubles up to a minute, so a client that
    writes straight to the broker is answered by the next wake that holds, not at the
    next boot of the runtime.
    """
    remaining = list(watched)
    failures: dict[str, int] = {}
    while remaining:
        try:
            batches = await consumer.getmany(timeout_ms=poll_timeout_ms)
        except Exception:  # boundary: a dead watch must not strand contracts
            logger.exception(
                "Boot subscription demand watch failed; starting every "
                "deferred contract now (OMN-18087)"
            )
            for topic in sorted({tp.topic for tp in remaining}):
                await _start_one(on_first_physical_record, topic)
            return
        waiting = {tp.topic for tp in remaining}
        arrived = sorted(
            {tp.topic for tp, records in batches.items() if records} & waiting
        )
        if not arrived:
            continue
        # Pause rather than reassign: reassigning resets every remaining
        # partition's position, and a record arriving in that gap is lost.
        started = [tp for tp in remaining if tp.topic in arrived]
        remaining = [tp for tp in remaining if tp.topic not in arrived]
        consumer.pause(*started)
        unwoken: list[str] = []
        for topic in arrived:
            if await _start_one(on_first_physical_record, topic):
                failures.pop(topic, None)
            else:
                unwoken.append(topic)
        if unwoken:
            await _rearm_unwoken(consumer, batches, started, unwoken, failures)
            remaining.extend(tp for tp in started if tp.topic in unwoken)


async def _rearm_unwoken(
    consumer: AIOKafkaConsumer,
    batches: dict[TopicPartition, list[ConsumerRecord[bytes, bytes]]],
    started: list[TopicPartition],
    unwoken: list[str],
    failures: dict[str, int],
) -> None:
    """Point each unwoken topic's partitions back at the record that asked, and read on."""
    for topic in unwoken:
        failures[topic] = failures.get(topic, 0) + 1
    worst = max(failures[topic] for topic in unwoken)
    delay = min(
        WAKE_RETRY_BACKOFF_SECONDS * 2 ** (worst - 1), WAKE_RETRY_BACKOFF_CAP_SECONDS
    )
    logger.warning(
        "Dormant consumer did not wake for topic(s) %s; reading the request again in "
        "%.0fs (attempt %d)",
        ", ".join(unwoken),
        delay,
        worst,
    )
    await asyncio.sleep(delay)
    again = [tp for tp in started if tp.topic in unwoken]
    for tp in again:
        records = batches.get(tp)
        if records:
            consumer.seek(tp, records[0].offset)
    consumer.resume(*again)


__all__: list[str] = [
    "IdleTopicWatch",
    "idle_watched_topics",
    "nothing_to_stop",
    "watch_for_first_records",
]

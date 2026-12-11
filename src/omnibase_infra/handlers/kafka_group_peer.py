# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether another live member of a consumer group holds a topic's partitions (OMN-26460).

A runtime member that holds no partition of a group can only learn from the
group coordinator whether a peer holds it: the dev runtime shares the consumer
groups of the projection nodes a dev-member host also runs (same
``KAFKA_INSTANCE_ID``), the broker gives that peer the partition, and the dev
member is then the standby Kafka intended. The records waiting are the peer's to
drain, and its own health surface reports whether it does.

The answer is read from the coordinator's DescribeGroups member assignments.
An Empty group, a group the coordinator does not know and a probe that cannot be
answered all read as no holder, so the outage verdict is kept.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import struct
from collections.abc import Awaitable, Callable
from functools import partial

from aiokafka.admin import AIOKafkaAdminClient
from aiokafka.coordinator.protocol import ConsumerProtocolMemberAssignment
from aiokafka.errors import KafkaError

from omnibase_infra.event_bus.kafka_auth import build_aiokafka_auth_kwargs
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.health.model_consumer_group_progress import (
    ConsumerGroupProgress,
)
from omnibase_infra.protocols.protocol_rejoinable_consumer import (
    ProtocolRejoinableConsumer,
)

logger = logging.getLogger(__name__)

# A DescribeGroups member row is (member_id, client_id, client_host, metadata,
# assignment); the assignment is the fifth cell.
_ASSIGNMENT_CELL = 4


async def group_peer_holds_partition(
    config: ModelKafkaEventBusConfig, topic: str, group_id: str
) -> bool:
    """True when a member of ``group_id`` holds at least one partition of ``topic``."""
    admin = AIOKafkaAdminClient(
        bootstrap_servers=config.bootstrap_servers,
        **build_aiokafka_auth_kwargs(config),
    )
    await admin.start()
    try:
        described = await admin.describe_consumer_groups([group_id])
    finally:
        await admin.close()
    for response in described:
        for _error, _group, _state, _type, _protocol, members in response.groups:
            for member in members:
                raw = member[_ASSIGNMENT_CELL]
                if not raw:
                    continue
                assigned = ConsumerProtocolMemberAssignment.decode(raw).assignment
                if any(name == topic and parts for name, parts in assigned):
                    return True
    return False


async def measure_group_backlog(
    consumer: ProtocolRejoinableConsumer,
    topic: str,
    timeout_seconds: float,
    peer_probe: Callable[[], Awaitable[bool]] | None,
    progress: ConsumerGroupProgress | None = None,
) -> tuple[int, bool]:
    """The GROUP's backlog over the whole topic, and whether it was measured.

    OMN-22291. Asked only when this member holds no assignment, where its own
    fetch position says nothing. The committed offsets come from the COORDINATOR,
    so they answer for partitions this member does not hold; the end offsets come
    from the leaders. A topic with no partition at all reports zero MEASURED:
    nothing is waiting, and a replacement would be handed the same nothing.
    Anything unread reports zero UNMEASURED, because a zero nobody measured must
    never be read as caught up.

    OMN-26460. A backlog with a live peer holding the partitions is the peer's to
    drain, so it reports zero measured: this member is the standby Kafka intended.
    An unanswered peer probe is no peer.

    OMN-27361. ``progress`` is the tracker of the group's committed total: the
    reading goes through it so the supervisor learns whether a sibling's commits
    are moving between probes.
    """
    tracker = progress if progress is not None else ConsumerGroupProgress()
    backlog, measured = tracker.reset()
    with contextlib.suppress(Exception):
        async with asyncio.timeout(timeout_seconds):
            backlog, measured = await tracker.read(consumer, topic)
    if backlog and peer_probe is not None:
        try:
            async with asyncio.timeout(timeout_seconds):
                if await peer_probe():
                    return 0, True
        except (OSError, KafkaError, TimeoutError, ValueError, struct.error):
            logger.debug("consumer_peer_probe_failed topic=%s", topic, exc_info=True)
    return backlog, measured


class GroupBacklogProbe:
    """One supervised group's backlog reading, peer probe and commit tracker."""

    def __init__(
        self,
        topic: str,
        group_id: str,
        timeout_seconds: float,
        peer_holds_assignment: Callable[[str, str], Awaitable[bool]] | None,
    ) -> None:
        self._topic = topic
        self._timeout_seconds = timeout_seconds
        self._peer_probe = peer_holds_assignment and partial(
            peer_holds_assignment, topic, group_id
        )
        self._progress = ConsumerGroupProgress()

    @property
    def advanced(self) -> bool:
        """Whether the group's committed total rose since the previous reading."""
        return self._progress.advanced

    async def measure(self, consumer: ProtocolRejoinableConsumer) -> tuple[int, bool]:
        """Return ``(backlog, measured)`` as :func:`measure_group_backlog` does."""
        return await measure_group_backlog(
            consumer,
            self._topic,
            self._timeout_seconds,
            self._peer_probe,
            self._progress,
        )


__all__ = ["GroupBacklogProbe", "group_peer_holds_partition", "measure_group_backlog"]

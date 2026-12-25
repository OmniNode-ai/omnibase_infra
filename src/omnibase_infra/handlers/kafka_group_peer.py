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
from collections.abc import Awaitable, Callable, Collection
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


def _holds(member: tuple[object, ...], topic: str) -> bool:
    """Whether one DescribeGroups member row holds a partition of ``topic``."""
    raw = member[_ASSIGNMENT_CELL]
    if not isinstance(raw, bytes) or not raw:
        return False
    assigned = ConsumerProtocolMemberAssignment.decode(raw).assignment
    return any(name == topic and parts for name, parts in assigned)


class GroupPeerStandbyCheck:
    """Which of a member's unassigned topics another live member holds (OMN-28296).

    A runtime started beside the one it replaces joins the same groups and holds
    no partition of a one-partition topic. ``/ready`` asks every few seconds, so
    one admin connection is kept and every group asked is described over it.
    The connection is bounded by ``consumer_stall_probe_timeout_seconds``; an
    unanswered or failed probe serves nothing.
    """

    def __init__(self, config: ModelKafkaEventBusConfig) -> None:
        self._config = config
        self._admin: AIOKafkaAdminClient | None = None
        self._lock = asyncio.Lock()

    async def held_by_peer(
        self, asks: Collection[tuple[str, str, str]]
    ) -> set[tuple[str, str, str]]:
        """Return the ``(topic, group_id, member_id)`` asks a peer serves.

        An ask is served only when the coordinator lists ``member_id`` as a
        member of the group (this consumer has joined and was not fenced off)
        and another member of the same group holds a partition of the topic.
        """
        if not asks:
            return set()
        try:
            async with asyncio.timeout(
                self._config.consumer_stall_probe_timeout_seconds
            ):
                async with self._lock:
                    members = await self._describe(sorted({g for _, g, _ in asks}))
        except (OSError, KafkaError, TimeoutError, ValueError, struct.error):
            logger.warning("consumer_group_standby_probe_failed", exc_info=True)
            await self.close()
            return set()
        served: set[tuple[str, str, str]] = set()
        for topic, group_id, member_id in asks:
            rows = members.get(group_id, ())
            if any(row[0] == member_id for row in rows) and any(
                row[0] != member_id and _holds(row, topic) for row in rows
            ):
                served.add((topic, group_id, member_id))
        return served

    async def _describe(
        self, group_ids: list[str]
    ) -> dict[str, list[tuple[object, ...]]]:
        if self._admin is None:
            admin = AIOKafkaAdminClient(
                bootstrap_servers=self._config.bootstrap_servers,
                **build_aiokafka_auth_kwargs(self._config),
            )
            try:
                await admin.start()
            except BaseException:
                await admin.close()
                raise
            self._admin = admin
        members: dict[str, list[tuple[object, ...]]] = {}
        # One group per request: aiokafka decodes a v3 reply with the v2 schema,
        # which leaves a trailing field per group and so misreads a second one.
        for group_id in group_ids:
            for response in await self._admin.describe_consumer_groups([group_id]):
                for group in response.groups:
                    members[group[1]] = list(group[5])
        return members

    async def close(self) -> None:
        """Drop the admin connection; the next ask opens a new one."""
        admin, self._admin = self._admin, None
        if admin is not None:
            with contextlib.suppress(OSError, KafkaError):
                await admin.close()


async def pull_consumer_served_by_peer(source: object) -> bool:
    """Whether a group peer holds every topic of a ``KafkaTransport`` standby.

    The gateway delivery watchdog reads an empty assignment as lost membership;
    a standby of a shared group holds no partition and has lost nothing
    (OMN-28296). Anything that is not a started, grouped consumer reads False.
    """
    consumer = getattr(source, "_consumer", None)
    group_id = getattr(source, "_group", None)
    config = getattr(source, "_config", None)
    if consumer is None or group_id is None or config is None:
        return False
    member_id = str(getattr(getattr(consumer, "_coordinator", None), "member_id", ""))
    refused = getattr(source, "_refused_physical_topics", ())
    asks = [
        (topic, str(group_id), member_id)
        for topic in getattr(source, "_physical_topics", ())
        if topic not in refused
    ]
    check = GroupPeerStandbyCheck(config)
    try:
        return bool(asks) and len(await check.held_by_peer(asks)) == len(asks)
    finally:
        await check.close()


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
            if any(_holds(member, topic) for member in members):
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


__all__ = [
    "GroupBacklogProbe",
    "GroupPeerStandbyCheck",
    "group_peer_holds_partition",
    "measure_group_backlog",
    "pull_consumer_served_by_peer",
]

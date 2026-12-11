# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration: a rebalance between consume and commit (OMN-27411).

Drives the concurrent consume loop of ``EventBusKafka`` end to end (poll,
dispatch, ledger, commit) against a consumer that enforces aiokafka's commit
rule: one partition in a commit that the consumer does not own refuses the
whole commit. A rebalance revokes partition 2 after its records were consumed
and before their commit. The still-owned partitions 0 and 1 must commit, and no
commit may ever name partition 2. No broker is needed; the consumer stands in
for the group protocol, as the other in-process event-bus integration tests do.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
from aiokafka.errors import IllegalStateError
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from tests.unit.event_bus.test_omn27411_commit_owned_partitions_only import (
    _config,
    _msg,
    _producer,
)

pytestmark = [pytest.mark.integration]

TOPIC = "omn27411-delegate-skill"
GROUP = "test.omnimarket.omn27411.integration.v1"


class _RevokingConsumer:
    """Owns 0, 1 and 2; partition 2 is revoked as the only fetch returns."""

    def __init__(self) -> None:
        self._fetched = False
        self._owned: set[int] = {0, 1, 2}
        self.commits: list[dict[int, int]] = []
        self.refused: list[set[int]] = []

    async def getmany(
        self, *_: TopicPartition, timeout_ms: int = 0, max_records: int | None = None
    ) -> dict[TopicPartition, list[Any]]:
        if self._fetched:
            await asyncio.sleep(0.01)
            return {}
        self._fetched = True
        batch = {
            TopicPartition(TOPIC, 0): [_msg(0, 10), _msg(0, 11)],
            TopicPartition(TOPIC, 1): [_msg(1, 20)],
            TopicPartition(TOPIC, 2): [_msg(2, 30), _msg(2, 31)],
        }
        # The rebalance lands between this consume and any commit.
        self._owned = {0, 1}
        return batch

    def assignment(self) -> set[TopicPartition]:
        return {TopicPartition(TOPIC, p) for p in self._owned}

    def seek(self, topic_partition: TopicPartition, offset: int) -> None:
        """Not reached: no record asks for a rewind."""

    async def commit(self, offsets: dict[TopicPartition, int]) -> None:
        unowned = {tp.partition for tp in offsets if tp.partition not in self._owned}
        if unowned:
            self.refused.append(unowned)
            raise IllegalStateError(f"Partition(s) {sorted(unowned)} not assigned")
        self.commits.append(
            {tp.partition: int(getattr(v, "offset", v)) for tp, v in offsets.items()}
        )

    async def stop(self) -> None:
        """Nothing to release."""


@pytest.mark.asyncio
async def test_rebalance_between_consume_and_commit_commits_owned_partitions() -> None:
    consumer = _RevokingConsumer()

    async def _dispatch(*_: Any, **__: Any) -> bool:
        await asyncio.sleep(0.02)
        return True

    with patch(
        "omnibase_infra.event_bus.event_bus_kafka.AIOKafkaProducer",
        return_value=_producer(),
    ):
        bus = EventBusKafka(config=_config())
        await bus.start()
        consumers: dict[Any, Any] = bus._group_consumers
        consumers[(TOPIC, GROUP)] = consumer
        bus.declare_consume_concurrency(
            topic=TOPIC, group_id=GROUP, max_in_flight_records=8
        )

        async def _subscriber(_message: Any) -> None:
            """Present so the records have a subscriber to reach."""

        bus._subscribers[TOPIC].append((GROUP, "omn27411-integration", _subscriber))
        with patch.object(bus, "_dispatch_to_subscriber", side_effect=_dispatch):
            task = asyncio.create_task(bus._consume_loop(TOPIC, GROUP, uuid4()))
            bus._group_consumer_tasks[(TOPIC, GROUP)] = task
            await asyncio.sleep(0.5)
            await bus.close()

    final: dict[int, int] = {}
    for commit in consumer.commits:
        final.update(commit)
    assert final.get(0) == 12 and final.get(1) == 21, (
        "owned partitions 0 and 1 must commit past their finished records "
        f"(commits={consumer.commits}, refused={consumer.refused})"
    )
    assert not consumer.refused, (
        f"a commit named a revoked partition: {consumer.refused}"
    )
    assert all(2 not in commit for commit in consumer.commits), consumer.commits

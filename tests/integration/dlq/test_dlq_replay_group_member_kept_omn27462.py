# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27462 — a trigger must not join and leave the replay group.

Measured on the dev runtime host 2026-12-13: the ``onex-dlq-replay`` group
rejoined about ten times a minute. Every DLQ record is a trigger for a drain,
a drain starts the consumer of each topic that still has an undrained record,
and the lease released that consumer at the end of the run. Each start is a
join (a rebalance of the shared group, plus the broker's initial rebalance
delay) and each stop a leave, so a topic that keeps a backlog (a halted
partition never commits past its failed record) cost two rebalances per
trigger for as long as it kept one.

The group member stays joined between runs: a run starts it when it is not
started and never stops it. Producers are not group members and keep their
last-holder stop (OMN-19241).

Evidence-Ticket: OMN-27462
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import pytest

from omnibase_infra.nodes.node_dlq_replay_effect.engine_dlq_replay import (
    DLQConsumer,
    DLQProducer,
    DLQQuarantineProducer,
    ModelDlqReplayEngineConfig,
)
from omnibase_infra.nodes.node_dlq_replay_effect.handlers.handler_dlq_replay import (
    HandlerDlqReplay,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_unparseable_dlq_record import (
    DlqDrainRecord,
)

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer

pytestmark = pytest.mark.integration

_EVENTS_DLQ = "test-dlq-events"


class _JoinCountingConsumer(DLQConsumer):
    """The real consumer lifecycle; ``start`` is a join and ``stop`` a leave."""

    def __init__(self, config: ModelDlqReplayEngineConfig) -> None:
        super().__init__(config)
        self.joins = 0
        self.leaves = 0

    async def start(self) -> None:
        self.joins += 1
        self._consumer = cast("AIOKafkaConsumer", object())
        self._started = True

    async def stop(self) -> None:
        self.leaves += 1
        self._started = False
        self._consumer = None

    async def commit_offsets(self, offsets: Mapping[tuple[str, int], int]) -> None:
        return None

    async def consume_messages(self) -> AsyncIterator[DlqDrainRecord]:
        return
        yield


class _Backlog:
    """A topic that always holds an undrained record, as a halted partition does."""

    async def undrained(self, topics: Sequence[str]) -> Mapping[str, int]:
        return dict.fromkeys(topics, 1)


class _ReplayProducer(DLQProducer):
    async def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False


class _QuarantineProducer(DLQQuarantineProducer):
    async def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False


def _handler(consumer: DLQConsumer) -> HandlerDlqReplay:
    return HandlerDlqReplay(
        consumers={_EVENTS_DLQ: consumer},
        producer=_ReplayProducer(_config()),
        quarantine_producer=_QuarantineProducer(_config()),
        backlog_probe=_Backlog(),
    )


def _config() -> ModelDlqReplayEngineConfig:
    return ModelDlqReplayEngineConfig(
        bootstrap_servers="test-broker:9092",
        dlq_topic=_EVENTS_DLQ,
        max_run_duration_seconds=2.0,
        idle_probe_seconds=0.05,
    )


@pytest.mark.asyncio
async def test_dlq_group_member_joins_once_across_many_triggers() -> None:
    consumer = _JoinCountingConsumer(_config())
    handler = _handler(consumer)

    for _ in range(10):
        await asyncio.wait_for(handler.run(), timeout=5.0)

    assert consumer.joins == 1, f"{consumer.joins} joins for 10 triggers"
    assert consumer.leaves == 0, f"{consumer.leaves} leaves for 10 triggers"

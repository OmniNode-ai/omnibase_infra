# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A standby member of a group a sibling is draining is never rejoined (OMN-27361).

The 2026-12-11 dev broker stall. The dev runtime is a standby member of every
projection group a lab-host member holds (OMN-26316, one partition per group,
the member's hostname sorts first). The standby holds no assignment and the
group has a backlog, which the OMN-22291 measurement graded
``stalled_no_assignment``. Every five minutes it was closed and a replacement
joined; each join rebalanced a one-partition group, the member's next commit
failed with ``CommitFailedError`` and its offset froze, so the backlog grew and
the standby read it as one more stall. Generation 5000 on
``projection_claude_hook_events``, lag past 94,000.

A standby's rejoin cannot hand it the partition, so the only thing it can
change is the sibling's generation. A group whose committed offset moved
between this supervisor's two probes has a member taking records: standby.
A group whose committed offset is frozen with a backlog is still the outage
OMN-18640 and OMN-22291 exist for.
"""

from __future__ import annotations

import pytest
from aiokafka.structs import TopicPartition

from omnibase_infra.event_bus.consumer_rejoin_policy import (
    ModelConsumerRejoinPolicy,
    evaluate_consumer_stall,
)
from omnibase_infra.event_bus.consumer_rejoin_supervisor import (
    ConsumerRejoinSupervisor,
)
from omnibase_infra.handlers.handler_consumer_coordinator_rejoin.handler import (
    HandlerConsumerCoordinatorRejoin,
)
from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
)
from omnibase_infra.models.health.model_consumer_poll_observation import (
    ModelConsumerPollObservation,
)
from omnibase_infra.protocols.protocol_rejoinable_consumer import (
    ProtocolRejoinableConsumer,
)
from tests.unit.event_bus.test_consumer_rejoin_on_coordinator_loss import (
    GROUP,
    TOPIC,
    FakeClock,
    FakeConsumer,
)

pytestmark = pytest.mark.unit

POLICY = ModelConsumerRejoinPolicy(
    stall_seconds=120.0,
    required_consecutive_stalls=3,
    rejoin_cooldown_seconds=300.0,
    sync_unready_seconds=600.0,
)

END = 9_689_000
START = 9_590_000


class _StandbyBehindASibling(FakeConsumer):
    """Holds nothing; the group's committed offset moves by ``step`` per read."""

    def __init__(self, *, step: int) -> None:
        super().__init__(
            member_id="standby",
            position=START,
            end_offsets=(END,),
            wedged=True,
            assigned=False,
            topic_partitions=(0,),
            group_committed=START,
        )
        self._step = step

    async def committed(self, partition: TopicPartition) -> int | None:
        value = await super().committed(partition)
        self._group_committed = (self._group_committed or START) + self._step
        return value


def _supervisor(clock: FakeClock, step: int) -> ConsumerRejoinSupervisor:
    async def _recreate() -> ProtocolRejoinableConsumer:
        return _StandbyBehindASibling(step=step)

    return ConsumerRejoinSupervisor(
        coordinator_handler=HandlerConsumerCoordinatorRejoin(),
        topic=TOPIC,
        group_id=GROUP,
        policy=POLICY,
        poll_timeout_ms=5_000,
        recreate_consumer=_recreate,
        clock=clock,
    )


async def _run(step: int, seconds: float) -> tuple[_StandbyBehindASibling, int]:
    clock = FakeClock()
    supervisor = _supervisor(clock, step)
    first = _StandbyBehindASibling(step=step)
    consumer: ProtocolRejoinableConsumer = first
    elapsed = 0.0
    while elapsed < seconds:
        clock.advance(50.0)
        elapsed += 50.0
        consumer = (await supervisor.next_batch(consumer)).consumer
    return first, len(supervisor.rejoin_events)


@pytest.mark.asyncio
async def test_a_standby_behind_a_draining_sibling_is_never_rejoined() -> None:
    first, rejoins = await _run(step=500, seconds=3_000.0)
    assert not first.stopped, "a rejoin of a standby only rebalances the sibling"
    assert rejoins == 0


@pytest.mark.asyncio
async def test_a_standby_behind_a_frozen_group_is_still_rejoined() -> None:
    """Negative control: nobody is taking the backlog, which is the outage."""
    first, rejoins = await _run(step=0, seconds=3_000.0)
    assert first.stopped
    assert rejoins >= 1


def test_the_policy_names_the_standby_verdict() -> None:
    observation = ModelConsumerPollObservation(
        topic=TOPIC,
        consumer_group=GROUP,
        seconds_since_last_record=3_000.0,
        assigned_partitions=0,
        broker_reachable=True,
        backlog_records=98_000,
        backlog_measured=True,
        group_committed_advanced=True,
    )
    verdict = evaluate_consumer_stall(observation, POLICY, prior_consecutive_stalls=2)
    assert verdict.reason is EnumConsumerStallReason.NOT_STALLED_IDLE
    assert not verdict.should_rejoin

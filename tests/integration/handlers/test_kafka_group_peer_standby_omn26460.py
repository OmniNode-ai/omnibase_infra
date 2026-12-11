# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A standby with a live peer holder reads a zero measured backlog (OMN-26460)."""

from __future__ import annotations

import pytest
from aiokafka.errors import KafkaError

from omnibase_infra.handlers.kafka_group_peer import measure_group_backlog
from tests.unit.event_bus.test_consumer_rejoin_on_coordinator_loss import FakeConsumer

pytestmark = pytest.mark.integration

TOPIC = "t"
COMMITTED = 100
BACKLOG = 682


def _standby() -> FakeConsumer:
    return FakeConsumer(
        member_id="standby",
        position=COMMITTED,
        end_offsets=(COMMITTED + BACKLOG,),
        wedged=True,
        assigned=False,
        topic_partitions=(0,),
        group_committed=COMMITTED,
    )


async def test_live_peer_makes_backlog_zero_measured() -> None:
    async def peer() -> bool:
        return True

    assert await measure_group_backlog(_standby(), TOPIC, 5.0, peer) == (0, True)


async def test_no_peer_keeps_backlog() -> None:
    async def peer() -> bool:
        return False

    assert await measure_group_backlog(_standby(), TOPIC, 5.0, peer) == (BACKLOG, True)
    assert await measure_group_backlog(_standby(), TOPIC, 5.0, None) == (BACKLOG, True)


async def test_failing_probe_keeps_backlog() -> None:
    async def peer() -> bool:
        raise KafkaError("probe failed")

    assert await measure_group_backlog(_standby(), TOPIC, 5.0, peer) == (BACKLOG, True)

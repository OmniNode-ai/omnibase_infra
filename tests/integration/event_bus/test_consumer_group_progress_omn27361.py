# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A group's committed offset is read through the consumer protocol as progress (OMN-27361).

Drives ``ConsumerGroupProgress`` against the ``ProtocolRejoinableConsumer``
surface the rejoin supervisor uses in production: the end offsets come from the
leaders and the committed offset from the coordinator, for a partition the
member does not hold. A group whose committed total rose between two reads is
draining; a group with a backlog and a frozen committed total is not.
"""

from __future__ import annotations

import pytest

from omnibase_infra.models.health.model_consumer_group_progress import (
    ConsumerGroupProgress,
)
from tests.unit.event_bus.test_consumer_rejoin_on_coordinator_loss import (
    TOPIC,
    FakeConsumer,
)

START = 9_590_000
END = 9_689_000


def _standby(committed: int) -> FakeConsumer:
    return FakeConsumer(
        member_id="standby",
        position=START,
        end_offsets=(END,),
        wedged=True,
        assigned=False,
        topic_partitions=(0,),
        group_committed=committed,
    )


@pytest.mark.asyncio
async def test_a_rising_committed_total_is_progress_with_a_backlog() -> None:
    progress = ConsumerGroupProgress()
    backlog, measured = await progress.read(_standby(START), TOPIC)
    assert measured
    assert backlog == END - START
    assert not progress.advanced, "the first reading has no prior to compare with"
    backlog, measured = await progress.read(_standby(START + 500), TOPIC)
    assert measured
    assert backlog == END - START - 500
    assert progress.advanced


@pytest.mark.asyncio
async def test_a_frozen_committed_total_with_a_backlog_is_not_progress() -> None:
    progress = ConsumerGroupProgress()
    await progress.read(_standby(START), TOPIC)
    backlog, measured = await progress.read(_standby(START), TOPIC)
    assert measured
    assert backlog == END - START
    assert not progress.advanced


@pytest.mark.asyncio
async def test_reset_reports_unmeasured() -> None:
    progress = ConsumerGroupProgress()
    await progress.read(_standby(START), TOPIC)
    assert progress.reset() == (0, False)
    assert not progress.advanced

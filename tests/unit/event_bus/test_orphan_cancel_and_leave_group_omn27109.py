# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109: a dispatch past its deadline is cancelled, and a member whose
orphans reach the limit leaves its consumer groups.

THE INCIDENT. On the dev lane on 2026-12-10 the runtime member on h051 held
the single partition of the projection consumer groups for 4600 s with 137
abandoned dispatches (limit 3). The deadline logged ``dispatch_deadline_exceeded``
and left each coroutine running; past the limit the member reported unhealthy
but never left its groups, so the healthy member on the newer build got no
partition and the projection went stale at 06:11Z.

WHAT THESE TESTS HOLD THE BUS TO.

* The task of a dispatch that outlives its deadline is cancelled, so a handler
  suspended on an await ends instead of running as an orphan.
* A dispatch that outlives its cancellation stays counted, and when the count
  reaches ``consumer_dispatch_orphan_limit`` the bus stops its consumers so
  the group rebalances to a healthy member.
* Below the limit the consumers stay, and a normal handler is untouched.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from tests.unit.event_bus.test_omn19355_dispatch_deadline import (
    GROUP,
    HUNG,
    TOPIC,
    _config,
    _Handlers,
    _Harness,
    _PartitionLog,
)

pytestmark = pytest.mark.unit


class _StoppableLog(_PartitionLog):
    """A partition log that records ``stop`` so a group departure is observable."""

    def __init__(self, offsets: list[int]) -> None:
        super().__init__(offsets)
        self.stops = 0

    async def stop(self) -> None:
        self.stops += 1


class _SuspendedHandlers(_Handlers):
    """The handler parks on an await, the shape of the 2026-12-10 orphans."""

    def __init__(self, *, hung: set[int], resist_cancel: bool) -> None:
        super().__init__(hung=hung)
        self.cancelled: list[int] = []
        self.resist_cancel = resist_cancel
        self.parked = asyncio.Event()

    async def __call__(self, offset: int) -> None:
        self.entered.append(offset)
        if offset not in self.hung:
            self.handled.append(offset)
            return
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.append(offset)
            if not self.resist_cancel:
                raise
            # A handler that swallows its cancellation and keeps running.
            while not self.release.is_set():
                await asyncio.sleep(0.01)


async def _until(predicate: Callable[[], bool], *, seconds: float = 3.0) -> bool:
    for _ in range(int(seconds / 0.02)):
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


@pytest.mark.asyncio
async def test_dispatch_deadline_cancels_the_suspended_handler() -> None:
    handlers = _SuspendedHandlers(hung={HUNG}, resist_cancel=False)
    log = _StoppableLog([HUNG, HUNG + 1])
    harness = _Harness(_config(), log, handlers)
    try:
        await harness.run()
        assert handlers.cancelled == [HUNG], (
            "the handler past its deadline was left running as an orphan"
        )
        assert harness.bus is not None
        bus = harness.bus
        assert await _until(
            lambda: bus.dispatch_deadline_status().orphaned_dispatches == 0
        ), "a cancelled dispatch must stop counting as an orphan"
        assert handlers.handled == [HUNG + 1]
        assert log.stops == 0, "one cancelled dispatch is below the limit"
    finally:
        handlers.release.set()
        await harness.close()


@pytest.mark.asyncio
async def test_orphans_at_the_limit_stop_the_consumers() -> None:
    handlers = _SuspendedHandlers(hung={HUNG}, resist_cancel=True)
    log = _StoppableLog([HUNG, HUNG + 1])
    harness = _Harness(_config(consumer_dispatch_orphan_limit=1), log, handlers)
    try:
        await harness.run()
        assert harness.bus is not None
        assert await _until(lambda: log.stops == 1), (
            "the member reached its orphan limit and kept its partition"
        )
        assert (TOPIC, GROUP) not in harness.bus._group_consumers
        health = await harness.bus.health_check()
        assert health["healthy"] is False
    finally:
        handlers.release.set()
        await harness.close()


@pytest.mark.asyncio
async def test_orphans_below_the_limit_keep_the_consumers() -> None:
    handlers = _SuspendedHandlers(hung={HUNG}, resist_cancel=True)
    log = _StoppableLog([HUNG, HUNG + 1])
    harness = _Harness(_config(consumer_dispatch_orphan_limit=3), log, handlers)
    try:
        await harness.run()
        assert harness.bus is not None
        await asyncio.sleep(0.2)
        assert log.stops == 0
        assert (TOPIC, GROUP) in harness.bus._group_consumers
    finally:
        handlers.release.set()
        await harness.close()

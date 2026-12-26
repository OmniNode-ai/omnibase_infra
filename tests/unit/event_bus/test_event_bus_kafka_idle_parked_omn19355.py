# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19355: an idle listener that stopped polling is restarted at the idle bound.

THE INCIDENT. A listener was evicted, joined again, got no sync and took
nothing for 29 minutes: the watchdog waited the whole poll-interval bound even
though no record was in dispatch.

The stored bound comes from a stand-in for the declared settings store, so the
bus reads it the way the runtime does. No broker and no store server.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import types
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4

import pytest

from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
)
from tests.unit.event_bus.test_consume_loop_survival_omn17427 import (
    GROUP,
    TOPIC,
    _config,
    _FakeClock,
    _Harness,
    _PartitionLog,
    _stop,
)

pytestmark = pytest.mark.unit

_SOURCE_MODULE = "omnimarket.handlers.overlay_store.declared_source"
_OVERLAY_ID = "runtime_consumer_idle_bound"
_IDLE = 2.0


class _Store:
    def __init__(self, record: Mapping[str, object] | None) -> None:
        self.record = record

    async def read_current(self, overlay_id: str) -> Mapping[str, object] | None:
        return self.record if overlay_id == _OVERLAY_ID else None


@contextmanager
def _declared_store(record: Mapping[str, object] | None) -> Iterator[None]:
    source = types.ModuleType(_SOURCE_MODULE)
    vars(source)["resolve_declared_overlay_store"] = lambda environ, **_: _Store(record)
    with (
        patch.dict(sys.modules, {_SOURCE_MODULE: source}),
        patch.dict("os.environ", {"ONEX_SETTINGS_STORE_KIND": "store_fake"}),
    ):
        yield


_STORED = {"document": {"idle_seconds": _IDLE}}


async def _never_polls() -> None:
    await asyncio.Event().wait()


async def _parked_listener(harness: _Harness, clock: _FakeClock) -> asyncio.Task[None]:
    """One poll, then a consume task that never polls again."""
    bus = harness.bus
    assert bus is not None
    bus._clock = clock
    await bus._rejoin_supervisor_for(TOPIC, GROUP).next_batch(harness.first)
    parked: asyncio.Task[None] = asyncio.create_task(_never_polls())
    bus._group_consumer_tasks[(TOPIC, GROUP)] = parked
    return parked


@pytest.mark.asyncio
async def test_an_idle_listener_is_restarted_past_the_stored_idle_bound() -> None:
    clock = _FakeClock()
    with _declared_store(_STORED):
        async with _Harness(
            _config(), _PartitionLog([]), [_PartitionLog([])]
        ) as harness:
            bus = harness.bus
            assert bus is not None
            parked = await _parked_listener(harness, clock)

            clock.now += _IDLE - 0.5
            await bus._check_consume_tasks()
            assert bus._group_consumer_tasks[(TOPIC, GROUP)] is parked

            clock.now += 1.0
            assert clock.now - 1000.0 < (
                bus.config.effective_consume_task_parked_after_seconds
            )
            await bus._check_consume_tasks()
            assert parked.cancelled(), "an idle parked listener must be restarted"
            assert [e.reason for e in bus.consumer_rejoin_events()] == [
                EnumConsumerStallReason.CONSUME_TASK_PARKED
            ]
            await _stop(bus)


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrency", [1, 2], ids=["serial", "concurrent"])
async def test_a_listener_with_a_record_in_dispatch_keeps_the_poll_interval_bound(
    concurrency: int,
) -> None:
    clock = _FakeClock()
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _slow(_offset: int) -> None:
        entered.set()
        await release.wait()

    log = _PartitionLog([0])
    with _declared_store(_STORED):
        async with _Harness(
            _config(consumer_dispatch_deadline_seconds=8.0),
            log,
            [_PartitionLog([])],
            handler=_slow,
        ) as harness:
            bus = harness.bus
            assert bus is not None
            log.on_drained = None
            bus._clock = clock
            bus._consume_concurrency[(TOPIC, GROUP)] = concurrency
            task = asyncio.create_task(bus._consume_loop(TOPIC, GROUP, uuid4()))
            bus._group_consumer_tasks[(TOPIC, GROUP)] = task
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            # The record is still running: age the poll clock past the idle
            # bound.
            clock.now += _IDLE + 1.0
            await bus._check_consume_tasks()
            assert bus._group_consumer_tasks[(TOPIC, GROUP)] is task
            assert bus.consumer_rejoin_events() == ()
            release.set()
            await _stop(bus)
            task.cancel()
            await asyncio.wait({task}, timeout=2.0)


@pytest.mark.asyncio
async def test_the_sweep_after_a_dispatch_ends_leaves_time_to_poll() -> None:
    clock = _FakeClock()
    with _declared_store(_STORED):
        async with _Harness(
            _config(), _PartitionLog([]), [_PartitionLog([])]
        ) as harness:
            bus = harness.bus
            assert bus is not None
            parked = await _parked_listener(harness, clock)
            clock.now += _IDLE + 1.0

            bus._active_serial_batches.add((TOPIC, GROUP))
            await bus._check_consume_tasks()
            bus._active_serial_batches.discard((TOPIC, GROUP))
            await bus._check_consume_tasks()
            assert bus._group_consumer_tasks[(TOPIC, GROUP)] is parked

            await bus._check_consume_tasks()
            assert parked.cancelled()
            await _stop(bus)


@pytest.mark.asyncio
async def test_an_unread_idle_bound_keeps_the_poll_interval_bound_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock()
    with caplog.at_level(logging.WARNING), _declared_store(None):
        async with _Harness(
            _config(), _PartitionLog([]), [_PartitionLog([])]
        ) as harness:
            bus = harness.bus
            assert bus is not None
            parked = await _parked_listener(harness, clock)
            bound = bus.config.effective_consume_task_parked_after_seconds

            clock.now += bound - 1.0
            await bus._check_consume_tasks()
            assert bus._group_consumer_tasks[(TOPIC, GROUP)] is parked

            clock.now += 2.0
            await bus._check_consume_tasks()
            assert parked.cancelled()
            await _stop(bus)
    assert "consumer_idle_bound_unread" in caplog.text

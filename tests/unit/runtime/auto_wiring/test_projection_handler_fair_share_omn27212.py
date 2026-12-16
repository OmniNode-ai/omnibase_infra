# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One projection handler cannot hold the whole shared projection gate (OMN-27212).

Read off the dev lane on 2026-12-14 (py-spy dumps, eight of eight): the runtime's
eight projection worker threads were held by one handler, ``SavingsProjectionWriter``
(six of eight, each parked in a runtime delivery), and the hook-event writer held
none. The loop-reading counter showed the hook-event projection at 42 seconds a
dispatch against 5 to 10 seconds for the other projections, and the consumer group
drained about 0.3 records a second against about 4 arriving.

A handler that declares one database loop (``onex_projection_single_loop_database``)
is a concurrent caller by design: the hook-event writer batches the messages in
flight into one write (OMN-27498), and an adapter-owner lock that admits one message
at a time makes every batch a batch of one.
"""

from __future__ import annotations

import asyncio

import pytest

from omnibase_infra.handlers.projection_database_ownership import (
    PROJECTION_HANDLER_SHARE,
    owned_database_gate,
    run_projection_blocking,
    serves_its_own_database,
)

#: The shared gate the runtime holds (``PROJECTION_HANDLER_MAX_INFLIGHT``).
GATE_SLOTS = 8
HOLD_SECONDS = 0.05


class _Adapter:
    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None


class _Injected:
    """A handler handed its database per call: owns no adapter."""


class _Owner:
    """A runner-shaped handler that owns an adapter and shares it across threads."""

    def __init__(self) -> None:
        self.db = _Adapter()


class _SingleLoopOwner(_Owner):
    """An adapter owner that declares every statement runs on one loop."""

    onex_projection_single_loop_database = True


def _gate() -> asyncio.Semaphore:
    return asyncio.Semaphore(GATE_SLOTS)


async def _hold(state: dict[str, int]) -> None:
    state["inside"] += 1
    state["peak"] = max(state["peak"], state["inside"])
    await asyncio.sleep(HOLD_SECONDS)
    state["inside"] -= 1


async def _run_calls(handler: object, gate: asyncio.Semaphore, calls: int) -> int:
    """Drive ``calls`` concurrent blocking invocations; return the peak inside."""
    state = {"inside": 0, "peak": 0}

    def _invoke() -> None:
        import time

        state["inside"] += 1
        state["peak"] = max(state["peak"], state["inside"])
        time.sleep(HOLD_SECONDS)
        state["inside"] -= 1

    await asyncio.gather(
        *(run_projection_blocking(handler, gate, _invoke) for _ in range(calls))
    )
    return state["peak"]


@pytest.mark.unit
def test_share_is_a_strict_part_of_the_gate() -> None:
    assert 1 <= PROJECTION_HANDLER_SHARE < GATE_SLOTS


@pytest.mark.unit
def test_one_handler_holds_no_more_than_its_share_of_the_gate() -> None:
    peak = asyncio.run(_run_calls(_Injected(), _gate(), calls=GATE_SLOTS * 3))
    assert peak <= PROJECTION_HANDLER_SHARE


@pytest.mark.unit
def test_a_second_handler_runs_while_the_first_saturates_its_share() -> None:
    """The savings case: handler A floods the gate; handler B must start at once."""

    async def _scenario() -> float:
        gate = _gate()
        loop = asyncio.get_running_loop()
        flood = [
            asyncio.create_task(_run_calls(_Injected(), gate, calls=GATE_SLOTS * 6))
        ]
        await asyncio.sleep(HOLD_SECONDS / 2)
        started = loop.time()
        await run_projection_blocking(_Injected(), gate, lambda: None)
        waited = loop.time() - started
        await asyncio.gather(*flood)
        return waited

    waited = asyncio.run(_scenario())
    # Before the share: B queued behind every flooded call (five full waves of 8).
    # After it: one slot is always free for B, so it waits at most one hold.
    assert waited < HOLD_SECONDS * 2.5


@pytest.mark.unit
def test_an_adapter_owner_is_still_admitted_one_at_a_time() -> None:
    owner = _Owner()
    assert serves_its_own_database(owner) is True
    assert asyncio.run(_run_calls(owner, _gate(), calls=6)) == 1


@pytest.mark.unit
def test_a_single_loop_owner_is_admitted_concurrently_up_to_its_share() -> None:
    owner = _SingleLoopOwner()
    assert serves_its_own_database(owner) is False
    peak = asyncio.run(_run_calls(owner, _gate(), calls=GATE_SLOTS * 2))
    assert 1 < peak <= PROJECTION_HANDLER_SHARE


@pytest.mark.unit
def test_owned_database_gate_still_serialises_a_plain_owner() -> None:
    owner = _Owner()
    state = {"inside": 0, "peak": 0}

    async def _one() -> None:
        async with owned_database_gate(owner):
            await _hold(state)

    async def _all() -> None:
        await asyncio.gather(*(_one() for _ in range(5)))

    asyncio.run(_all())
    assert state["peak"] == 1

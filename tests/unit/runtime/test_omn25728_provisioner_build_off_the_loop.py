# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Building the TopicProvisioner must not hold the boot event loop (OMN-25728).

``TopicProvisioner.__init__`` walks the contracts root and parses every
``contract.yaml`` to build its topic set. Measured against the omnimarket
contract set that is 3.9 s of synchronous work; inside CI's narrower root it is
1.0 to 1.2 s. ``_build_kafka_topic_provisioner`` is a plain ``def``, so calling
it directly from a coroutine runs that walk on the loop thread and nothing else
on the loop progresses while it does.

The composed-runtime boot check (OMN-26336) samples the stack of any callback
that outlives its 1 s bound and is red when it finds one. It found this one on
omnimarket PRs 7148, 6700 and 7197 (jobs 142489080893, 141977787194,
141918164226), each reporting the same stack:

    runtime_host_process.py:_start_runtime
      > _start_pattern_b_broker
        > _provision_pattern_b_command_topic
          > _build_kafka_topic_provisioner        1.063 / 1.208 / 1.007 s

Both callers are coroutines, so the build belongs on a worker thread. These
tests fail when either caller calls it inline again.

Related Tickets:
    - OMN-25728: the shared composed-runtime-boot red, fixed at its source.
    - OMN-26336: the boot check whose loop-hold sampler reported it.
    - OMN-17857: the caller that provisions the Pattern B command topic.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from omnibase_infra.event_bus.service_topic_manager import TopicProvisioner
from tests.unit.runtime.test_omn17857_pattern_b_boot_topic_provision import (
    _COMMAND_TOPIC,
    _build_process,
    _EphemeralLaneBroker,
)

pytestmark = pytest.mark.unit

_BUILD_SECONDS = 0.3
_HEARTBEAT_SECONDS = 0.02


@pytest.mark.asyncio
async def test_provisioner_build_does_not_run_on_the_loop_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The synchronous build runs on a worker thread, not the loop's own."""
    lane = _EphemeralLaneBroker()
    process = _build_process(monkeypatch, lane)
    loop_thread = threading.current_thread()
    built_on: list[threading.Thread] = []

    def _slow_build() -> _EphemeralLaneBroker:
        built_on.append(threading.current_thread())
        time.sleep(_BUILD_SECONDS)
        return lane

    monkeypatch.setattr(process, "_build_kafka_topic_provisioner", _slow_build)

    await process._provision_pattern_b_command_topic(_COMMAND_TOPIC)

    assert built_on, "the provisioner build never ran"
    assert built_on[0] is not loop_thread, (
        "TopicProvisioner is built on the event loop thread, so its contract "
        "walk holds the loop for its whole duration (OMN-25728)"
    )


@pytest.mark.asyncio
async def test_the_loop_keeps_running_while_the_provisioner_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A heartbeat task keeps ticking across the build.

    This is the property the composed-runtime boot check measures: no callback
    outlives the 1 s bound. A heartbeat that stops counting is a held loop.
    """
    lane = _EphemeralLaneBroker()
    process = _build_process(monkeypatch, lane)
    ticks = 0

    async def _heartbeat() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(_HEARTBEAT_SECONDS)
            ticks += 1

    def _slow_build() -> _EphemeralLaneBroker:
        time.sleep(_BUILD_SECONDS)
        return lane

    monkeypatch.setattr(process, "_build_kafka_topic_provisioner", _slow_build)

    beat = asyncio.create_task(_heartbeat())
    try:
        await asyncio.sleep(0)
        before = ticks
        await process._provision_pattern_b_command_topic(_COMMAND_TOPIC)
        during = ticks - before
    finally:
        beat.cancel()

    expected = int(_BUILD_SECONDS / _HEARTBEAT_SECONDS) // 2
    assert during >= expected, (
        f"the loop ticked {during} times across a {_BUILD_SECONDS:g}s build, "
        f"expected at least {expected}: the build is holding the loop"
    )


def test_the_build_itself_is_synchronous_and_worth_moving() -> None:
    """Control: TopicProvisioner's constructor really is the blocking work.

    Without this, a green pair above could mean the build became free rather
    than that it moved off the loop.
    """
    assert not asyncio.iscoroutinefunction(TopicProvisioner.__init__), (
        "TopicProvisioner.__init__ is synchronous; if that changes, these "
        "tests are measuring the wrong thing"
    )

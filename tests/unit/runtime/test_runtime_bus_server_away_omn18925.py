# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The server stays away longer than the client gives up (OMN-18925).

The broker is a fake: publish raises what ``EventBusKafka`` raises once its
retries are spent, and start refuses while the server is down.
"""

from __future__ import annotations

import asyncio
import inspect
import subprocess
import sys
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from omnibase_infra.errors import InfraConnectionError, InfraTimeoutError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.handlers.event_bus_recovering import EventBusRecovering
from omnibase_infra.handlers.handler_bus_watch import WatchedEventBus
from omnibase_infra.runtime import service_kernel
from omnibase_infra.services.health_checker import ServiceHealth
from tests.unit.runtime.test_runtime_bus_lost_broker_refuses_ready import make_bus

pytestmark = pytest.mark.unit


def make_watched_bus() -> tuple[WatchedEventBus, ...]:
    bus, *rest = make_bus()
    bus.__class__ = WatchedEventBus
    return (cast("WatchedEventBus", bus), *rest)


class FakeServer:
    up = True


def fake_kafka(monkeypatch: pytest.MonkeyPatch, bus: EventBusRecovering) -> FakeServer:
    server = FakeServer()

    async def start(self: EventBusKafka) -> None:
        if not server.up:
            raise InfraConnectionError("broker unavailable")
        self._started = True
        self._shutdown = False
        self._producer = MagicMock(_closed=False, stop=AsyncMock())

    async def publish(self: EventBusKafka, *args: object) -> None:
        raise InfraConnectionError("Failed to publish after 4 attempts")

    async def no_wait(delay: float) -> None:
        await asyncio.sleep(0.01)

    monkeypatch.setattr(EventBusKafka, "start", start)
    monkeypatch.setattr(EventBusKafka, "publish", publish)
    monkeypatch.setattr(bus, "_sleep_before_retry", no_wait)
    return server


async def lose_server_with_cancelled_publisher(
    monkeypatch: pytest.MonkeyPatch, bus: EventBusRecovering, server: FakeServer
) -> None:
    """The publisher's own deadline cancels it while the alarm is still waiting."""
    alarm_entered = asyncio.Event()

    async def hung_alarm(alarm: object) -> None:
        alarm_entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(bus, "_record_consumer_rejoin_alarm", hung_alarm)
    server.up = False
    publisher = asyncio.create_task(bus.publish("events", None, b"x"))
    await asyncio.wait_for(alarm_entered.wait(), 1)
    publisher.cancel()
    with pytest.raises(asyncio.CancelledError):
        await publisher


async def wait_ready_flag(bus: EventBusRecovering) -> None:
    async with asyncio.timeout(2):
        while bus._broker_lost:
            await asyncio.sleep(0.01)


async def test_cancelled_publisher_still_reconnects_after_server_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, *_ = make_watched_bus()
    server = fake_kafka(monkeypatch, bus)
    await bus.start()
    try:
        await lose_server_with_cancelled_publisher(monkeypatch, bus, server)
        await asyncio.sleep(0.1)  # several attempts fail while it is away
        assert bus._broker_lost
        server.up = True
        await wait_ready_flag(bus)
    finally:
        await bus.close()


async def test_a_dead_recovery_worker_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, *_ = make_watched_bus()
    server = fake_kafka(monkeypatch, bus)
    await bus.start()
    try:
        server.up = False
        with pytest.raises(InfraConnectionError):
            await bus.publish("events", None, b"x")
        worker = bus._recovery_task
        assert worker is not None
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        server.up = True
        assert bus._watch_recovery()
        await wait_ready_flag(bus)
    finally:
        await bus.close()


async def test_recovery_that_never_returns_ends_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, *_ = make_watched_bus()
    server = fake_kafka(monkeypatch, bus)
    now = [0.0]
    exits: list[int] = []
    bus._clock = lambda: now[0]
    bus._exit_process = exits.append
    await bus.start()
    hang = asyncio.Event()

    async def hung_close() -> None:
        await hang.wait()

    try:
        monkeypatch.setattr(bus, "_close_kafka_transport", hung_close)
        server.up = False
        with pytest.raises(InfraConnectionError):
            await bus.publish("events", None, b"x")
        now[0] = 899.0
        assert bus._watch_recovery()
        assert exits == []
        now[0] = 900.0
        bus._watch_recovery()
        assert exits == [1]
    finally:
        hang.set()
        await bus.close()


async def test_server_away_longer_than_the_send_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real publish path: a send that never resolves hits the send limit."""
    bus, *_ = make_watched_bus()
    bus._timeout_seconds = 1
    bus._max_retry_attempts = 0
    server_up = True
    sends: list[float] = []

    async def send(*args: object, **kwargs: object) -> None:
        sends.append(asyncio.get_running_loop().time())
        await asyncio.Event().wait()

    async def start(self: EventBusKafka) -> None:
        if not server_up:
            raise InfraConnectionError("broker unavailable")
        self._started = True
        self._shutdown = False
        self._producer = MagicMock(_closed=False, stop=AsyncMock(), send=send)

    async def no_wait(delay: float) -> None:
        await asyncio.sleep(0.01)

    monkeypatch.setattr(EventBusKafka, "start", start)
    monkeypatch.setattr(bus, "_sleep_before_retry", no_wait)
    await bus.start()
    try:
        server_up = False
        began = asyncio.get_running_loop().time()
        with pytest.raises((InfraConnectionError, InfraTimeoutError)):
            await asyncio.wait_for(bus.publish("events", None, b"x"), 10)
        assert sends
        assert asyncio.get_running_loop().time() - began >= 1
        assert bus._broker_lost
        await asyncio.sleep(0.2)  # still away, past the limit: attempts go on
        assert bus._broker_lost
        assert not bus.recovery_verdict().stalled
        server_up = True
        await wait_ready_flag(bus)
    finally:
        await bus.close()


async def live_status(bus: EventBusRecovering) -> int:
    """``GET /health`` as the liveness probe reads it, over the real route."""

    async def health_check() -> dict[str, object]:
        bus_health = await bus.health_check()
        healthy = bool(bus_health["healthy"])
        return {
            "healthy": healthy and not bus_health.get("degraded"),
            "degraded": healthy and bool(bus_health.get("degraded")),
            "is_running": True,
            "event_bus_healthy": healthy,
        }

    runtime = MagicMock(health_check=health_check, tick_scheduler=None)
    health = ServiceHealth(runtime=runtime, port=0)
    async with TestClient(TestServer(health._build_app())) as client:
        return (await client.get("/health")).status


async def test_liveness_reads_the_recovery_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus, *_ = make_watched_bus()
    server = fake_kafka(monkeypatch, bus)
    now = [0.0]
    bus._clock = lambda: now[0]
    bus._exit_process = lambda code: None
    await bus.start()
    try:
        server.up = False
        with pytest.raises(InfraConnectionError):
            await bus.publish("events", None, b"x")
        assert await live_status(bus) == 200  # lost, and being retried
        now[0] = 900.0
        assert await live_status(bus) == 503  # lost past the bound
        now[0] = 0.0
        worker = bus._recovery_task
        assert worker is not None
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert await live_status(bus) == 503  # lost, and nothing retrying
    finally:
        await bus.close()


async def outage_until_the_process_ends() -> None:
    """Child process: only the supervisor loop acts, and the exit is the real one."""
    bus, *_ = make_watched_bus()
    bus._recovery_policy = bus._recovery_policy.model_copy(
        update={
            "empty_assignment_check_seconds": 0.01,
            "lost_broker_exit_after_seconds": 900.0,
        }
    )
    now = [0.0]
    bus._clock = lambda: now[0]
    with pytest.MonkeyPatch.context() as patch:
        server = fake_kafka(patch, bus)
        await bus.start()
        server.up = False
        with pytest.raises(InfraConnectionError):
            await bus.publish("events", None, b"x")
        dead = bus._recovery_task
        assert dead is not None
        dead.cancel()
        async with asyncio.timeout(5):
            while bus._recovery_task is dead or bus._recovery_task is None:
                await asyncio.sleep(0.01)
        assert not bus._recovery_task.done()
        print("worker-restarted", flush=True)
        now[0] = 900.0
        await asyncio.sleep(5)
    print("process-still-alive", flush=True)


def test_the_supervisor_loop_restarts_the_worker_and_ends_the_process() -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio; "
            f"from {__name__} import outage_until_the_process_ends as run; "
            "asyncio.run(run())",
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert child.stdout.split() == ["worker-restarted"], child.stderr[-4000:]
    assert "has not recovered Kafka" in child.stderr, child.stderr[-4000:]
    assert child.returncode == 1


def test_the_kernel_builds_the_watched_bus() -> None:
    source = inspect.getsource(service_kernel)
    assert "WatchedEventBus(" in source

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""/health reads degraded when the runtime tick has stopped (OMN-20867).

The dev lane's tick stopped for 21 minutes while the runtime stayed ready.
"""

from __future__ import annotations

import asyncio
import json
import signal
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import web

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime import service_kernel
from omnibase_infra.runtime.models import ModelRuntimeSchedulerConfig
from omnibase_infra.runtime.runtime_scheduler import RuntimeScheduler
from omnibase_infra.services.health_checker import ServiceHealth
from omnibase_infra.topics import SUFFIX_RUNTIME_TICK

pytestmark = pytest.mark.unit


def _scheduler(
    publish: AsyncMock, tick_interval_ms: int = 100, limit: int | None = 4
) -> RuntimeScheduler:
    bus = MagicMock(spec=ProtocolEventBusLike)
    bus.publish_envelope = publish
    return RuntimeScheduler(
        config=ModelRuntimeSchedulerConfig(
            tick_interval_ms=tick_interval_ms,
            **({} if limit is None else {"stale_tick_intervals": limit}),
            tick_topic=SUFFIX_RUNTIME_TICK,
            max_tick_jitter_ms=0,
            persist_sequence_number=False,
            valkey_host="localhost",
        ),
        event_bus=bus,
    )


async def _health_status(
    scheduler: RuntimeScheduler, healthy: bool = True
) -> tuple[int, str]:
    runtime = MagicMock()
    runtime.health_check = AsyncMock(
        return_value={"healthy": healthy, "degraded": False, "is_running": True}
    )
    server = ServiceHealth(runtime=runtime, version="1.0.0")
    server.tick_scheduler = scheduler
    response = await server._handle_health(MagicMock(spec=web.Request))
    assert response.text is not None
    return response.status, json.loads(response.text)["status"]


async def test_ticking_scheduler_reads_healthy() -> None:
    scheduler = _scheduler(AsyncMock())
    await scheduler.start()
    try:
        await asyncio.sleep(0.7)
        assert await _health_status(scheduler) == (200, "healthy")
    finally:
        await scheduler.stop()


async def test_no_tick_for_the_configured_intervals_reads_degraded() -> None:
    async def hang(**_kwargs: object) -> None:
        await asyncio.sleep(1.0)

    scheduler = _scheduler(AsyncMock(side_effect=hang))
    await scheduler.start()
    try:
        assert await _health_status(scheduler) == (200, "healthy")
        await asyncio.sleep(0.7)
        assert await _health_status(scheduler) == (200, "degraded")
    finally:
        await scheduler.stop()
    assert not await scheduler.has_stale_tick()


def test_the_limit_is_read_from_the_tick_setting_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VALKEY_HOST", "localhost")
    monkeypatch.setenv("ONEX_RUNTIME_SCHEDULER_STALE_TICK_INTERVALS", "7")

    assert ModelRuntimeSchedulerConfig.default().stale_tick_intervals == 7


async def _never(**_kwargs: object) -> None:
    await asyncio.Event().wait()


async def test_a_stale_tick_does_not_soften_an_unhealthy_status() -> None:
    scheduler = _scheduler(AsyncMock(side_effect=_never))
    await scheduler.start()
    try:
        await asyncio.sleep(0.7)
        assert await scheduler.has_stale_tick()
        assert await _health_status(scheduler, healthy=False) == (503, "unhealthy")
    finally:
        await scheduler.stop()


async def test_the_default_limit_is_sixty_intervals() -> None:
    # 10 ms ticks: the default limit is 0.6 s after start.
    scheduler = _scheduler(
        AsyncMock(side_effect=_never), tick_interval_ms=10, limit=None
    )
    await scheduler.start()
    try:
        await asyncio.sleep(0.3)
        assert not await scheduler.has_stale_tick()
        await asyncio.sleep(0.6)
        assert await scheduler.has_stale_tick()
    finally:
        await scheduler.stop()


async def test_the_kernel_hands_the_tick_scheduler_to_health(
    monkeypatch: pytest.MonkeyPatch,
    mock_wire_infrastructure: MagicMock,
    mock_inmemory_runtime_config: MagicMock,
) -> None:
    monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)
    health = MagicMock()
    health.start = AsyncMock()
    health.stop = AsyncMock()
    health.drain_shared_listener = AsyncMock()
    runtime = MagicMock()
    runtime.stop = AsyncMock()

    async def start_runtime() -> None:
        callback, args = callbacks[signal.SIGTERM]
        callback(*args)

    callbacks: dict[signal.Signals, tuple[Callable[..., None], tuple[object, ...]]] = {}
    runtime.start = AsyncMock(side_effect=start_runtime)
    bus = MagicMock(spec=EventBusInmemory)
    bus.start = AsyncMock()
    bus.close = AsyncMock()
    bus.subscribe = AsyncMock(return_value=AsyncMock())
    bus.publish_envelope = AsyncMock()
    scheduler = MagicMock()
    scheduler.stop = AsyncMock()
    loop = asyncio.get_running_loop()

    def register(
        sig: signal.Signals, callback: Callable[..., None], *args: object
    ) -> None:
        callbacks[sig] = (callback, args)

    with (
        patch.object(loop, "add_signal_handler", side_effect=register),
        patch.object(loop, "remove_signal_handler"),
        patch.object(service_kernel, "RuntimeHostProcess", return_value=runtime),
        patch.object(
            service_kernel,
            "start_lane_runtime_scheduler",
            AsyncMock(return_value=scheduler),
        ),
        patch(
            "omnibase_infra.backends.auto_configure.select_event_bus", return_value=bus
        ),
        patch(
            "omnibase_infra.services.health_checker.ServiceHealth", return_value=health
        ),
    ):
        async with asyncio.timeout(30):
            assert await service_kernel.bootstrap() == 0

    assert health.tick_scheduler is scheduler

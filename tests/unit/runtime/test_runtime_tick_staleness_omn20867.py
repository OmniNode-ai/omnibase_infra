# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""/health reads degraded when the runtime tick has stopped (OMN-20867).

The dev lane's tick stopped for 21 minutes while the runtime stayed ready.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web

from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.models import ModelRuntimeSchedulerConfig
from omnibase_infra.runtime.runtime_scheduler import RuntimeScheduler
from omnibase_infra.services.health_checker import ServiceHealth
from omnibase_infra.topics import SUFFIX_RUNTIME_TICK

pytestmark = pytest.mark.unit


def _scheduler(publish: AsyncMock) -> RuntimeScheduler:
    bus = MagicMock(spec=ProtocolEventBusLike)
    bus.publish_envelope = publish
    return RuntimeScheduler(
        config=ModelRuntimeSchedulerConfig(
            tick_interval_ms=100,
            stale_tick_intervals=4,
            tick_topic=SUFFIX_RUNTIME_TICK,
            max_tick_jitter_ms=0,
            persist_sequence_number=False,
            valkey_host="localhost",
        ),
        event_bus=bus,
    )


async def _health_status(scheduler: RuntimeScheduler) -> tuple[int, str]:
    runtime = MagicMock()
    runtime.health_check = AsyncMock(
        return_value={"healthy": True, "degraded": False, "is_running": True}
    )
    server = ServiceHealth(runtime=runtime, version="1.0.0")
    server.attach_tick_scheduler(scheduler)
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

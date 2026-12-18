# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26448: a failed mount lifespan answers 503 only under its own prefix.

One door's startup failure used to make every request on the runtime's port
answer 503, ``/health`` included. The 503 now covers the failed mount's
``path_prefix`` and ``/health/detailed`` names it as a degraded detail.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.services.health_checker import ServiceHealth
from tests.unit.handlers.http_mount.test_asgi_mounts_omn21288 import (
    _bound_port,
    _manifest,
    _mount_block,
    _mounted,
)

pytestmark = pytest.mark.unit


async def _server() -> ServiceHealth:
    runtime = MagicMock()
    runtime.health_check = AsyncMock(
        return_value={"healthy": True, "is_running": True, "degraded": False}
    )
    runtime.readiness_check = AsyncMock(return_value={"ready": False})
    server = ServiceHealth(runtime=runtime, port=0, host="127.0.0.1")
    await server.start()
    return server


async def _get(base: str, path: str) -> tuple[int, str]:
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{base}{path}") as response:
            return response.status, await response.text()


async def test_failed_mount_answers_503_only_under_its_prefix(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        _mount_block("/api/v1", "create_app"),
        _mount_block("/broken", "create_app_failing_lifespan"),
    )
    server = await _server()
    try:
        with pytest.raises(RuntimeHostError, match="database unreachable"):
            await _mounted(server, manifest)
        base = f"http://127.0.0.1:{_bound_port(server)}"
        status, body = await _get(base, "/broken/anything")
        assert status == 503
        assert "database unreachable" in body
        for path in ("/health", "/ready", "/api/v1/patterns", "/not-mounted"):
            status, body = await _get(base, path)
            assert '"status": "unavailable"' not in body, (path, status)
        assert (await _get(base, "/health"))[0] == 200
        assert (await _get(base, "/ready"))[0] == 503
    finally:
        await server.stop()


async def test_health_detailed_names_the_failed_mount(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path, _mount_block("/broken", "create_app_failing_lifespan")
    )
    server = await _server()
    try:
        with pytest.raises(RuntimeHostError):
            await _mounted(server, manifest)
        base = f"http://127.0.0.1:{_bound_port(server)}"
        _, body = await _get(base, "/health/detailed")
        assert '"status": "unavailable"' not in body
        assert "http_mount_failures" in body
        assert "/broken" in body
        assert "database unreachable" in body
    finally:
        await server.stop()


async def test_ready_answers_503_while_a_mount_has_not_started(
    tmp_path: Path,
) -> None:
    server = await _server()
    try:
        server.attach_manifest(
            _manifest(tmp_path, _mount_block("/api/v1", "create_app"))
        )
        # Mount declared and prepared; its lifespan task has not run yet.
        base = f"http://127.0.0.1:{_bound_port(server)}"
        status, _ = await _get(base, "/ready")
        assert status == 503
        # Not started is not failed: no mount is recorded as failed.
        assert server._http_mounts.failed_mounts == ()
        if server._mount_task is not None:
            await server._mount_task
    finally:
        await server.stop()

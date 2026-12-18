# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed mount lifespan answers 503 only under its prefix on the real port (OMN-26448).

The contract is loaded from disk through ``discover_contracts_from_paths``, the
server listens on a real TCP port, and the requests are real HTTP.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import aiohttp
import pytest

from omnibase_infra.errors import RuntimeHostError
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.services.health_checker import ServiceHealth

pytestmark = pytest.mark.integration

FIXTURES = "tests.unit.handlers.http_mount.asgi_fixtures"


async def test_failed_mount_503_is_scoped_to_its_prefix_on_the_real_port(
    tmp_path: Path,
) -> None:
    path = tmp_path / "contract.yaml"
    path.write_text(
        "name: node_http_mount_failing\n"
        "node_type: EFFECT_GENERIC\n"
        "contract_version: {major: 1, minor: 0, patch: 0}\n"
        "http_mount:\n"
        f'  factory: "{FIXTURES}:create_app_failing_lifespan"\n'
        '  path_prefix: "/broken"\n',
        encoding="utf-8",
    )
    manifest = discover_contracts_from_paths([path])
    assert not manifest.errors
    server = ServiceHealth(runtime=MagicMock(), port=0, host="127.0.0.1")
    await server.start()
    try:
        server.attach_manifest(manifest)
        assert server._mount_task is not None
        with pytest.raises(RuntimeHostError, match="database unreachable"):
            await server._mount_task
        base = f"http://127.0.0.1:{int(server._site.port)}"
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base}/broken/x") as response:
                assert response.status == 503
            async with session.get(f"{base}/health") as response:
                assert '"unavailable"' not in await response.text()
    finally:
        await server.stop()

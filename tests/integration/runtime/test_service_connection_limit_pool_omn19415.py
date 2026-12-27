# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool opened by service name is bounded by the stored limit (OMN-19415).

Runs the declared key file, the limit read, the pool provider and asyncpg over a
real socket. The peer answers the Postgres startup exchange and nothing else, so
the test needs no server and never skips. Only the settings store is the suite's
stand-in. A profile that states it has no store takes the driver's own default.
"""

from __future__ import annotations

import asyncio
import inspect

import asyncpg
import pytest

from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit

pytestmark = pytest.mark.integration


def _message(kind: bytes, body: bytes) -> bytes:
    return kind + (len(body) + 4).to_bytes(4, "big") + body


# AuthenticationOk, two parameters, the backend key, then ready for a query.
_GREETING = (
    _message(b"R", (0).to_bytes(4, "big"))
    + _message(b"S", b"server_version\x0016.0\x00")
    + _message(b"S", b"client_encoding\x00UTF8\x00")
    + _message(b"K", (1).to_bytes(4, "big") + (2).to_bytes(4, "big"))
    + _message(b"Z", b"I")
)


@pytest.mark.parametrize("stated_absent", [False, True], ids=["stored", "no-store"])
async def test_pool_opened_by_service_name_takes_its_limit(
    monkeypatch: pytest.MonkeyPatch, stated_absent: bool
) -> None:
    expected = 5
    if stated_absent:
        monkeypatch.setenv("ONEX_SETTINGS_STORE_ABSENT", "true")
        driver = inspect.signature(asyncpg.create_pool).parameters
        expected = driver["max_size"].default
    startups: list[bytes] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        size = int.from_bytes(await reader.readexactly(4), "big")
        startups.append(await reader.readexactly(size - 4))
        writer.write(_GREETING)
        await writer.drain()
        # The client waits for this side to close once it says Terminate.
        await reader.read(1)
        writer.close()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        pool = await ModelDbConnectionLimit.open_pool(
            "dlq_plugin", f"postgresql://u@127.0.0.1:{port}/d?sslmode=disable"
        )
        try:
            assert pool.get_max_size() == expected
            assert pool.get_min_size() == 1
            assert pool.get_size() == 1
        finally:
            await asyncio.wait_for(pool.close(), timeout=10)

    assert len(startups) == 1
    assert b"database\x00d\x00" in startups[0]

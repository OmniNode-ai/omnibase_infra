# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The durable pull cursor of the HTTPS inbound leg (OMN-27600).

Kept in the same edge-local SQLite file as the dedupe markers, so the cursor and
the markers it depends on share one mount and one fate. ``synchronous=FULL``
makes a returned ``save`` durable. The scope names the route, the tenant and the
machine: a cursor is opaque and means nothing to another of them.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS gateway_pull_cursor (
    scope TEXT PRIMARY KEY,
    cursor TEXT NOT NULL
)
"""


class NodeGatewayPullCursor:
    """Load and save one scope's cursor; each call uses its own connection."""

    def __init__(self, *, path: Path, scope: str) -> None:
        self._path = path
        self._scope = scope

    async def load(self) -> str | None:
        """The last confirmed cursor, or None before the first confirmation."""
        return await asyncio.to_thread(self._load_sync)

    async def save(self, cursor: str) -> None:
        """Durably replace the cursor before returning."""
        await asyncio.to_thread(self._save_sync, cursor)

    def _connect(self) -> sqlite3.Connection:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(  # no-contract-check: injected store boundary
            self._path
        )
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute(_SCHEMA)
        return connection

    def _load_sync(self) -> str | None:
        with contextlib.closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT cursor FROM gateway_pull_cursor WHERE scope = ?",
                (self._scope,),
            ).fetchone()
        return None if row is None else str(row[0])

    def _save_sync(self, cursor: str) -> None:
        with contextlib.closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO gateway_pull_cursor (scope, cursor) VALUES (?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET cursor = excluded.cursor",
                (self._scope, cursor),
            )


__all__ = ["NodeGatewayPullCursor"]

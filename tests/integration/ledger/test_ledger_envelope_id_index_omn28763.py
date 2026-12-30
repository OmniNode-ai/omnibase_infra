# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""With step 122, a ledger row is found by its envelope id through an index (OMN-28763).

A holder of one event asks the ledger for its row by the envelope id. Step 122 builds the index CONCURRENTLY, so writers keep
writing while it fills, and it rebuilds rather than trust an INVALID index an
interrupted build may have left behind.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

if TYPE_CHECKING:
    import asyncpg

    from omnibase_infra.nodes.node_ledger_write_effect.handlers.handler_ledger_append import (
        HandlerLedgerAppend,
    )
    from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_FORWARD = Path(__file__).resolve().parents[3] / "docker/migrations/forward"
_ROLLBACK = Path(__file__).resolve().parents[3] / "docker/migrations/rollback"

_TOPIC = "test.scale.v1"
_HELD_OFFSET = 500
_SEEDED_BYTES = b"x" * 256
_APPENDED_BYTES = b"record a broker issued again from a log it lost"

# One million rows of 256 bytes at offsets 0 to 999999 of one partition.
_SEED = """
INSERT INTO public.event_ledger (topic, partition, kafka_offset, event_value, envelope_id)
SELECT 'test.scale.v1', 0, g, repeat('x', 256)::bytea, gen_random_uuid()
FROM generate_series(0, 999999) AS g
"""
_INSERT = (
    "INSERT INTO public.event_ledger "
    "(topic, partition, kafka_offset, event_value, envelope_id) "
    "VALUES (%s, 0, %s, 'x', %s)"
)
_BY_ENVELOPE = (
    "SELECT envelope_id, event_value FROM public.event_ledger WHERE envelope_id = $1"
)
_BY_PLACE = (
    "SELECT envelope_id, event_value FROM public.event_ledger "
    "WHERE topic = $1 AND partition = $2 AND kafka_offset = $3"
)


def _apply(postgres: EphemeralPostgres, number: str) -> tuple[int, str]:
    (migration,) = _FORWARD.glob(f"{number}_*.sql")
    applied = postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
    return applied.returncode, applied.stderr


def _value(text: bytes) -> str:
    return base64.b64encode(text).decode("ascii")


@pytest.fixture
def postgres_dsn(ephemeral_postgres: EphemeralPostgres) -> str:
    """A cluster of this test's own, holding a million rows.

    The rows go in first, so the later steps build their indexes over a filled
    table, as they would on a database that is in use.
    """
    for number in ("044", "045"):
        code, message = _apply(ephemeral_postgres, number)
        assert code == 0, message
    seeded = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-c", _SEED)
    assert seeded.returncode == 0, seeded.stderr
    for number in ("119", "120", "122"):
        code, message = _apply(ephemeral_postgres, number)
        assert code == 0, message
    analyzed = ephemeral_postgres.psql(
        "-v", "ON_ERROR_STOP=1", "-c", "ANALYZE public.event_ledger"
    )
    assert analyzed.returncode == 0, analyzed.stderr
    return (
        f"postgresql://postgres@/postgres?host={ephemeral_postgres.socket_dir}"
        f"&port={ephemeral_postgres.port}"
    )


async def _timed_read(
    conn: asyncpg.Connection,
    query: str,
    *values: object,
) -> tuple[list[asyncpg.Record], float]:
    """Run one read, and say how long it took."""
    started = time.perf_counter()
    rows = list(await conn.fetch(query, *values))
    return rows, time.perf_counter() - started


async def _plan(conn: asyncpg.Connection, query: str, *values: object) -> str:
    """The plan of a read as EXPLAIN (FORMAT JSON) writes it."""
    fragments = await conn.fetch("EXPLAIN (FORMAT JSON) " + query, *values)
    plan = "".join(fragment[0] for fragment in fragments)
    json.loads(plan)  # FORMAT JSON owes us one whole JSON document
    return plan


@pytest.mark.asyncio
@pytest.mark.timeout(600)
async def test_envelope_id_uses_an_index_at_a_million_rows(
    postgres_dsn: str,
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
) -> None:
    import asyncpg

    envelope = uuid4()
    appended = await ledger_append_handler.append(
        make_ledger_payload(
            topic=_TOPIC,
            partition=0,
            kafka_offset=_HELD_OFFSET,
            event_value=_value(_APPENDED_BYTES),
            envelope_id=envelope,
        )
    )
    assert appended.duplicate is False

    place = (_TOPIC, 0, _HELD_OFFSET)

    conn: asyncpg.Connection = await asyncpg.connect(postgres_dsn)
    try:
        envelope_rows, envelope_seconds = await _timed_read(
            conn, _BY_ENVELOPE, envelope
        )
        position_rows, position_seconds = await _timed_read(conn, _BY_PLACE, *place)

        assert len(envelope_rows) == 1
        assert envelope_rows[0]["envelope_id"] == envelope
        assert envelope_rows[0]["event_value"] == _APPENDED_BYTES
        assert envelope_seconds < 1.0
        assert len(position_rows) == 2
        assert {row["event_value"] for row in position_rows} == {
            _SEEDED_BYTES,
            _APPENDED_BYTES,
        }
        assert position_seconds < 1.0

        envelope_plan = await _plan(conn, _BY_ENVELOPE, envelope)
        assert "idx_event_ledger_envelope_id" in envelope_plan, envelope_plan
        assert '"Seq Scan"' not in envelope_plan, envelope_plan

        position_plan = await _plan(conn, _BY_PLACE, *place)
        assert '"Seq Scan"' not in position_plan, position_plan
    finally:
        await conn.close()


def test_an_invalid_leftover_index_is_rebuilt_by_step_122(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    code, message = _apply(ephemeral_postgres, "044")
    assert code == 0, message

    seeded = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "INSERT INTO public.event_ledger "
        "(topic, partition, kafka_offset, event_value, envelope_id) "
        "VALUES ('test.scale.v1', 0, 1, 'x', '44444444-4444-4444-4444-444444444444'), "
        "('test.scale.v1', 0, 2, 'x', '44444444-4444-4444-4444-444444444444')",
    )
    assert seeded.returncode == 0, seeded.stderr

    refused = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE UNIQUE INDEX CONCURRENTLY idx_event_ledger_envelope_id "
        "ON public.event_ledger (envelope_id)",
    )
    assert refused.returncode != 0, refused.stdout

    leftover = ephemeral_postgres.psql(
        "-tAc",
        "SELECT indisvalid FROM pg_index WHERE indexrelid = "
        "to_regclass('public.idx_event_ledger_envelope_id')",
    )
    assert leftover.stdout.strip() == "f"

    code, message = _apply(ephemeral_postgres, "122")
    assert code == 0, message

    rebuilt = ephemeral_postgres.psql(
        "-tAc",
        "SELECT indisvalid, indisunique FROM pg_index WHERE indexrelid = "
        "to_regclass('public.idx_event_ledger_envelope_id')",
    )
    valid, unique = rebuilt.stdout.strip().split("|")
    assert valid == "t"
    assert unique == "f"


def test_step_122_lets_writers_write_while_it_builds(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    code, message = _apply(ephemeral_postgres, "044")
    assert code == 0, message

    held = ephemeral_postgres.connect()
    try:
        writer = held.cursor()
        writer.execute(_INSERT, (_TOPIC, 7, str(uuid4())))

        built: list[tuple[int, str]] = []

        def _build() -> None:
            built.append(_apply(ephemeral_postgres, "122"))

        builder = threading.Thread(target=_build)
        builder.start()

        watcher = ephemeral_postgres.connect()
        watcher.autocommit = True
        try:
            queued = False
            poll = watcher.cursor()
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                poll.execute(
                    "SELECT 1 FROM pg_stat_activity "
                    "WHERE wait_event_type = 'Lock' AND query ILIKE 'CREATE INDEX%'"
                )
                if poll.fetchone() is not None:
                    queued = True
                    break
                time.sleep(0.25)
            assert queued, (
                "no session was seen waiting on a lock to build the index of "
                "step 122 within 30s"
            )
        finally:
            watcher.close()

        newcomer = ephemeral_postgres.connect()
        try:
            other = newcomer.cursor()
            other.execute("SET lock_timeout = '3s'")
            other.execute(_INSERT, (_TOPIC, 8, str(uuid4())))
            newcomer.commit()
        finally:
            newcomer.close()

        held.commit()
        builder.join(timeout=120.0)
        assert not builder.is_alive()
        assert built[0][0] == 0, built[0][1]
    finally:
        held.close()


def test_step_122_runs_twice_and_its_rollback_removes_the_index(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    code, message = _apply(ephemeral_postgres, "044")
    assert code == 0, message

    for _ in range(2):
        code, message = _apply(ephemeral_postgres, "122")
        assert code == 0, message

    (rollback,) = _ROLLBACK.glob("rollback_122_*.sql")
    removed = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(rollback))
    assert removed.returncode == 0, removed.stderr

    gone = ephemeral_postgres.psql(
        "-tAc",
        "SELECT to_regclass('public.idx_event_ledger_envelope_id') IS NULL",
    )
    assert gone.stdout.strip() == "t"

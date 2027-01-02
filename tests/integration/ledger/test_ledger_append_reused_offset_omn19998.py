# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A record that cannot be stored is an error, never a duplicate (OMN-28425).

A broker that loses its log issues offsets from zero again while the ledger
keeps its rows. Such a record was discarded and reported as a duplicate, with
no error, so nobody saw the ledger stop.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import pytest

from omnibase_infra.errors import RuntimeHostError

if TYPE_CHECKING:
    import asyncpg

    from omnibase_infra.nodes.node_ledger_write_effect.handlers.handler_ledger_append import (
        HandlerLedgerAppend,
    )
    from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


_FORWARD = Path(__file__).resolve().parents[3] / "docker/migrations/forward"


@pytest.fixture
def postgres_dsn(ephemeral_postgres: EphemeralPostgres) -> str:
    """A cluster of this test's own, so the proof never skips for want of one."""
    for number in ("044", "045", "119"):
        for migration in _FORWARD.glob(f"{number}_*.sql"):
            applied = ephemeral_postgres.psql(
                "-v", "ON_ERROR_STOP=1", "-f", str(migration)
            )
            assert applied.returncode == 0, applied.stderr
    return (
        f"postgresql://postgres:unused@/postgres?host={ephemeral_postgres.socket_dir}"
        f"&port={ephemeral_postgres.port}"
    )


def _value(text: bytes) -> str:
    return base64.b64encode(text).decode("ascii")


@pytest.mark.asyncio
async def test_a_new_record_at_a_held_position_is_an_error_and_a_repeat_is_not(
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
    cleanup_event_ledger: list[UUID | None],
) -> None:
    offset = int(uuid4().int % (2**62))
    stored = make_ledger_payload(kafka_offset=offset, event_value=_value(b"before"))
    after_reset = make_ledger_payload(kafka_offset=offset, event_value=_value(b"after"))

    first = await ledger_append_handler.append(stored)
    cleanup_event_ledger.append(first.ledger_entry_id)
    repeat = await ledger_append_handler.append(stored)

    assert (first.duplicate, repeat.duplicate) == (False, True)
    with pytest.raises(RuntimeHostError, match="another record holds its broker"):
        await ledger_append_handler.append(after_reset)


@pytest.mark.asyncio
async def test_a_runtime_built_before_the_change_still_writes(
    postgres_pool: asyncpg.Pool,
    cleanup_event_ledger: list[UUID | None],
) -> None:
    """The statement of the released writer, beside the new key, as during a roll."""
    released = """
        INSERT INTO event_ledger (topic, partition, kafka_offset, event_value)
        VALUES ($1, 0, $2, $3)
        ON CONFLICT (topic, partition, kafka_offset) DO NOTHING
        RETURNING ledger_entry_id
    """
    row = ("test.omn19998.released-writer", int(uuid4().int % (2**62)), b"record")
    async with postgres_pool.acquire() as conn:
        keys = await conn.fetchval(
            "SELECT count(*) FROM pg_index WHERE indisvalid AND indexrelid IN "
            "('uk_event_ledger_kafka_position'::regclass, "
            "'uk_event_ledger_kafka_record'::regclass)"
        )
        written = await conn.fetchval(released, *row)
        cleanup_event_ledger.append(written)
        repeat = await conn.fetchval(released, *row)

    assert keys == 2
    assert written is not None
    assert repeat is None


@pytest.mark.asyncio
async def test_duplicate_needs_proof(
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
    cleanup_event_ledger: list[UUID | None],
    postgres_pool: asyncpg.Pool,
) -> None:
    """A blocked insert with nothing at its position is not a duplicate."""
    index = "duplicate_needs_proof_event_type_idx"
    async with postgres_pool.acquire() as conn:
        await conn.execute(f"CREATE UNIQUE INDEX {index} ON event_ledger (event_type)")
    try:
        first_offset = int(uuid4().int % (2**62))
        second_offset = int(uuid4().int % (2**62))
        first = make_ledger_payload(
            kafka_offset=first_offset, event_value=_value(b"first"), event_type="x"
        )
        second = make_ledger_payload(
            kafka_offset=second_offset, event_value=_value(b"second"), event_type="x"
        )
        stored = await ledger_append_handler.append(first)
        cleanup_event_ledger.append(stored.ledger_entry_id)
        assert stored.duplicate is False
        with pytest.raises(
            RuntimeHostError, match="no record holds its broker position"
        ):
            await ledger_append_handler.append(second)
        async with postgres_pool.acquire() as conn:
            count = await conn.fetchval(
                "SELECT count(*) FROM event_ledger WHERE event_type = $1", "x"
            )
        assert count == 1
        repeat = await ledger_append_handler.append(first)
        assert repeat.duplicate is True
    finally:
        async with postgres_pool.acquire() as conn:
            await conn.execute(f"DROP INDEX IF EXISTS {index}")

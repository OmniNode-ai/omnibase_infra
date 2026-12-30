# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""With migration 120, a new record at a reused broker offset is stored (OMN-28449).

A broker that loses its log issues offsets from zero again while the ledger
keeps its rows. Until the position-only keys go, such a record is an error
(OMN-28425) and is not kept.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest

if TYPE_CHECKING:
    from omnibase_infra.nodes.node_ledger_write_effect.handlers.handler_ledger_append import (
        HandlerLedgerAppend,
    )
    from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_FORWARD = Path(__file__).resolve().parents[3] / "docker/migrations/forward"


def _apply(postgres: EphemeralPostgres, number: str) -> tuple[int, str]:
    (migration,) = _FORWARD.glob(f"{number}_*.sql")
    applied = postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
    return applied.returncode, applied.stderr


@pytest.fixture
def postgres_dsn(ephemeral_postgres: EphemeralPostgres) -> str:
    """A cluster of this test's own, so the proof never skips for want of one."""
    for number in ("044", "045", "119", "120"):
        code, message = _apply(ephemeral_postgres, number)
        assert code == 0, message
    return (
        f"postgresql://postgres@/postgres?host={ephemeral_postgres.socket_dir}"
        f"&port={ephemeral_postgres.port}"
    )


def _value(text: bytes) -> str:
    return base64.b64encode(text).decode("ascii")


@pytest.mark.asyncio
async def test_a_new_record_at_a_held_position_is_stored_and_a_repeat_is_not(
    ledger_append_handler: HandlerLedgerAppend,
    make_ledger_payload: Callable[..., Any],
) -> None:
    offset = int(uuid4().int % (2**62))
    before = make_ledger_payload(kafka_offset=offset, event_value=_value(b"before"))
    after = make_ledger_payload(kafka_offset=offset, event_value=_value(b"after"))

    results = [
        await ledger_append_handler.append(record)
        for record in (before, after, before, after)
    ]

    assert [r.duplicate for r in results] == [False, False, True, True]


def test_the_old_keys_stay_while_a_new_key_is_missing(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    for number in ("044", "045"):
        code, message = _apply(ephemeral_postgres, number)
        assert code == 0, message

    code, message = _apply(ephemeral_postgres, "120")

    kept = ephemeral_postgres.psql(
        "-tAc",
        "SELECT count(*) FROM pg_constraint WHERE conname IN "
        "('uk_event_ledger_kafka_position', 'uk_validation_ledger_kafka_position')",
    )
    assert code != 0
    assert "migration 120 refused" in message
    assert kept.stdout.strip() == "2"

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unique partial index on event_ledger.event_seq (OMN-28763)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_FORWARD = Path(__file__).resolve().parents[3] / "docker/migrations/forward"
_ROLLBACK = Path(__file__).resolve().parents[3] / "docker/migrations/rollback"


def _run(ephemeral_postgres: EphemeralPostgres, sql: str) -> str:
    result = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-At", "-c", sql)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _apply(
    ephemeral_postgres: EphemeralPostgres, path: Path
) -> subprocess.CompletedProcess[str]:
    return ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))


def _apply_number(ephemeral_postgres: EphemeralPostgres, number: str) -> None:
    for migration in sorted(_FORWARD.glob(f"{number}_*.sql")):
        result = _apply(ephemeral_postgres, migration)
        assert result.returncode == 0, result.stderr


def _apply_base(ephemeral_postgres: EphemeralPostgres) -> None:
    for number in ("044", "045", "119"):
        _apply_number(ephemeral_postgres, number)


def _apply_123(ephemeral_postgres: EphemeralPostgres) -> None:
    result = _apply(ephemeral_postgres, _FORWARD / "123_add_event_ledger_event_seq.sql")
    assert result.returncode == 0, result.stderr


def _apply_124(ephemeral_postgres: EphemeralPostgres) -> None:
    # CREATE INDEX CONCURRENTLY cannot run inside a transaction block;
    # psql -f applies the file outside one.
    result = _apply(
        ephemeral_postgres, _FORWARD / "124_index_event_ledger_event_seq.sql"
    )
    assert result.returncode == 0, result.stderr


def _apply_base_123_124(ephemeral_postgres: EphemeralPostgres) -> None:
    _apply_base(ephemeral_postgres)
    _apply_123(ephemeral_postgres)
    _apply_124(ephemeral_postgres)


_INSERT_SQL = (
    "INSERT INTO public.event_ledger (topic, partition, kafka_offset, event_value) "
    "VALUES ('{}', 0, {}, '\\x01')"
)
_SET_NUMBER_SQL = "UPDATE public.event_ledger SET event_seq = {} WHERE kafka_offset = 2"
_COUNT_NUMBER_SQL = "SELECT count(*) FROM public.event_ledger WHERE event_seq = {}"


def _insert(
    ephemeral_postgres: EphemeralPostgres, offset: int, topic: str = "test.omn28763"
) -> None:
    _run(ephemeral_postgres, _INSERT_SQL.format(topic, offset))


def _index_exists(ephemeral_postgres: EphemeralPostgres) -> str:
    return _run(
        ephemeral_postgres,
        "SELECT count(*) FROM pg_class WHERE relname = 'uq_event_ledger_event_seq' "
        "AND relkind = 'i'",
    )


def test_event_seq_index_is_valid_unique_and_partial(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base_123_124(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    flags = _run(
        ephemeral_postgres,
        "SELECT indisvalid, indisready, indisunique FROM pg_index "
        "WHERE indexrelid = 'public.uq_event_ledger_event_seq'::regclass",
    )
    assert flags == "t|t|t"
    predicate = _run(
        ephemeral_postgres,
        "SELECT pg_get_expr(indpred, indrelid) FROM pg_index "
        "WHERE indexrelid = 'public.uq_event_ledger_event_seq'::regclass",
    )
    assert "event_seq IS NOT NULL" in predicate


def test_event_seq_index_leaves_unnumbered_rows_alone(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _insert(ephemeral_postgres, 2)
    _apply_123(ephemeral_postgres)
    _apply_124(ephemeral_postgres)
    assert _index_exists(ephemeral_postgres) == "1"
    assert (
        _run(
            ephemeral_postgres,
            "SELECT count(*) FROM public.event_ledger WHERE event_seq IS NULL",
        )
        == "2"
    )


def test_event_seq_index_refuses_the_same_number_twice(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base_123_124(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _insert(ephemeral_postgres, 2)
    first = _run(
        ephemeral_postgres,
        "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 1",
    )
    result = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-c",
        _SET_NUMBER_SQL.format(first),
    )
    assert result.returncode != 0
    assert "unique" in result.stderr.lower() or "duplicate" in result.stderr.lower()
    assert (
        _run(
            ephemeral_postgres,
            _COUNT_NUMBER_SQL.format(first),
        )
        == "1"
    )


def test_event_seq_index_applies_twice_and_rolls_back(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base_123_124(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _insert(ephemeral_postgres, 2)
    before = _run(
        ephemeral_postgres,
        "SELECT kafka_offset, event_seq FROM public.event_ledger ORDER BY kafka_offset",
    )
    result = _apply(
        ephemeral_postgres, _FORWARD / "124_index_event_ledger_event_seq.sql"
    )
    assert result.returncode == 0, result.stderr
    result = _apply(
        ephemeral_postgres, _ROLLBACK / "rollback_124_index_event_ledger_event_seq.sql"
    )
    assert result.returncode == 0, result.stderr
    assert _index_exists(ephemeral_postgres) == "0"
    assert (
        _run(
            ephemeral_postgres,
            "SELECT kafka_offset, event_seq FROM public.event_ledger ORDER BY kafka_offset",
        )
        == before
    )
    _apply_124(ephemeral_postgres)
    assert _index_exists(ephemeral_postgres) == "1"


def _index_valid(ephemeral_postgres: EphemeralPostgres) -> str:
    return _run(
        ephemeral_postgres,
        "SELECT indisvalid FROM pg_index "
        "WHERE indexrelid = 'public.uq_event_ledger_event_seq'::regclass",
    )


def test_event_seq_index_is_built_without_stopping_writers(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _apply_123(ephemeral_postgres)
    # Only a build that lets writers go on is refused inside a transaction.
    result = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "--single-transaction",
        "-f",
        str(_FORWARD / "124_index_event_ledger_event_seq.sql"),
    )
    assert result.returncode != 0
    assert "CONCURRENTLY" in result.stderr
    assert _index_exists(ephemeral_postgres) == "0"


def test_event_seq_index_a_failed_build_is_never_taken_for_finished(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _apply_123(ephemeral_postgres)
    for offset in (1, 2, 3):
        _insert(ephemeral_postgres, offset)
    first = _run(
        ephemeral_postgres,
        "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 1",
    )
    _run(ephemeral_postgres, _SET_NUMBER_SQL.format(first))
    forward = _FORWARD / "124_index_event_ledger_event_seq.sql"

    built = _apply(ephemeral_postgres, forward)
    assert built.returncode != 0
    assert _index_valid(ephemeral_postgres) == "f"

    again = _apply(ephemeral_postgres, forward)
    assert again.returncode != 0
    assert "is not valid" in again.stderr
    assert _index_valid(ephemeral_postgres) == "f"

    undone = _apply(
        ephemeral_postgres, _ROLLBACK / "rollback_124_index_event_ledger_event_seq.sql"
    )
    assert undone.returncode == 0, undone.stderr
    _run(ephemeral_postgres, _SET_NUMBER_SQL.format(1000))
    _apply_124(ephemeral_postgres)
    assert _index_valid(ephemeral_postgres) == "t"
    assert _run(ephemeral_postgres, "SELECT count(*) FROM public.event_ledger") == "3"

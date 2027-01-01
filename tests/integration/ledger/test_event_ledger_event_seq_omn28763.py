# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""event_seq numbers new event_ledger rows only (OMN-28763)."""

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


_INSERT_SQL = (
    "INSERT INTO public.event_ledger (topic, partition, kafka_offset, event_value) "
    "VALUES ('{}', 0, {}, '\\x01')"
)


def _insert(
    ephemeral_postgres: EphemeralPostgres, offset: int, topic: str = "test.omn28763"
) -> None:
    _run(ephemeral_postgres, _INSERT_SQL.format(topic, offset))


def test_event_seq_stored_rows_stay_without_a_number(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _insert(ephemeral_postgres, 2)
    _apply_123(ephemeral_postgres)
    _insert(ephemeral_postgres, 3)
    _insert(ephemeral_postgres, 4)
    _insert(ephemeral_postgres, 5)
    rows = _run(
        ephemeral_postgres,
        "SELECT coalesce(event_seq::text, 'NULL') FROM public.event_ledger "
        "ORDER BY kafka_offset",
    ).splitlines()
    assert rows[:2] == ["NULL", "NULL"]
    numbers = [int(value) for value in rows[2:]]
    assert len(numbers) == 3 and len(set(numbers)) == 3 and numbers == sorted(numbers)


def test_event_seq_applies_twice_unchanged(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _apply_123(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    first = int(
        _run(
            ephemeral_postgres,
            "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 1",
        )
    )
    _apply_123(ephemeral_postgres)
    _insert(ephemeral_postgres, 2)
    second = int(
        _run(
            ephemeral_postgres,
            "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 2",
        )
    )
    assert second > first


def test_event_seq_writer_without_ownership_can_insert(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _run(
        ephemeral_postgres,
        "CREATE ROLE seq_writer LOGIN; CREATE ROLE seq_reader LOGIN;",
    )
    _run(
        ephemeral_postgres, "GRANT SELECT, INSERT ON public.event_ledger TO seq_writer;"
    )
    _run(ephemeral_postgres, "GRANT SELECT ON public.event_ledger TO seq_reader;")
    _apply_123(ephemeral_postgres)
    _run(
        ephemeral_postgres,
        "SET ROLE seq_writer; INSERT INTO public.event_ledger "
        "(topic, partition, kafka_offset, event_value) "
        "VALUES ('test.omn28763.writer', 0, 1, '\\x01')",
    )
    assert (
        _run(
            ephemeral_postgres,
            "SELECT event_seq IS NOT NULL FROM public.event_ledger "
            "WHERE kafka_offset = 1",
        )
        == "t"
    )
    assert (
        _run(
            ephemeral_postgres,
            "SELECT has_sequence_privilege('seq_reader', "
            "'public.event_ledger_event_seq', 'USAGE')",
        )
        == "f"
    )


def test_event_seq_repeat_insert_stores_nothing(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _apply_123(ephemeral_postgres)
    statement = (
        "INSERT INTO public.event_ledger (topic, partition, kafka_offset, event_value) "
        "VALUES ('test.omn28763.repeat', 0, 1, '\\x01') "
        "ON CONFLICT (topic, partition, kafka_offset) DO NOTHING"
    )
    _run(ephemeral_postgres, statement)
    first = int(
        _run(
            ephemeral_postgres,
            "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 1",
        )
    )
    _run(ephemeral_postgres, statement)
    assert _run(ephemeral_postgres, "SELECT count(*) FROM public.event_ledger") == "1"
    _insert(ephemeral_postgres, 2, topic="test.omn28763.repeat")
    second = int(
        _run(
            ephemeral_postgres,
            "SELECT event_seq FROM public.event_ledger WHERE kafka_offset = 2",
        )
    )
    assert second > first


def test_event_seq_rollback_keeps_the_events(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _apply_123(ephemeral_postgres)
    _insert(ephemeral_postgres, 2)
    result = _apply(
        ephemeral_postgres, _ROLLBACK / "rollback_123_add_event_ledger_event_seq.sql"
    )
    assert result.returncode == 0, result.stderr
    assert (
        _run(
            ephemeral_postgres,
            "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'public' "
            "AND table_name = 'event_ledger' AND column_name = 'event_seq'",
        )
        == "0"
    )
    assert (
        _run(
            ephemeral_postgres,
            "SELECT count(*) FROM pg_class WHERE relname = 'event_ledger_event_seq' "
            "AND relkind = 'S'",
        )
        == "0"
    )
    assert _run(ephemeral_postgres, "SELECT count(*) FROM public.event_ledger") == "2"
    _apply_123(ephemeral_postgres)
    assert _run(ephemeral_postgres, "SELECT count(*) FROM public.event_ledger") == "2"


def test_event_seq_rollback_drops_a_counter_left_without_an_owner(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _apply_base(ephemeral_postgres)
    _insert(ephemeral_postgres, 1)
    _apply_123(ephemeral_postgres)
    # A column dropped with the sequence ownership broken first leaves the
    # counter behind as an orphan; the rollback must still remove it, with
    # every event kept.
    _run(
        ephemeral_postgres,
        "ALTER SEQUENCE public.event_ledger_event_seq OWNED BY NONE; "
        "ALTER TABLE public.event_ledger DROP COLUMN event_seq",
    )
    result = _apply(
        ephemeral_postgres, _ROLLBACK / "rollback_123_add_event_ledger_event_seq.sql"
    )
    assert result.returncode == 0, result.stderr
    assert (
        _run(
            ephemeral_postgres,
            "SELECT count(*) FROM pg_class WHERE relname = 'event_ledger_event_seq' "
            "AND relkind = 'S'",
        )
        == "0"
    )
    assert _run(ephemeral_postgres, "SELECT count(*) FROM public.event_ledger") == "1"

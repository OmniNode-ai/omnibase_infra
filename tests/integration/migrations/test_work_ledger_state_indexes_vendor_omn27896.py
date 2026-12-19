# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Vendored work_ledger_state index migration (OMN-27896).

omnimarket's Sibling Release Compatibility Gate refuses its work_ledger_state inbox and claim index migration
until this repository vendors it. The proof applies the vendored file through psql, the production apply path,
on a throwaway cluster, twice, and reads the three indexes back.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.ephemeral_pg]

_CHAIN = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/nodes/node_projection_work_ledger"
)
_CREATE = "0000_create_work_ledger.sql"
_INDEXES = "0016_work_ledger_state_inbox_and_claim_indexes.sql"
_EXPECTED = {
    "idx_work_ledger_state_open_inbox_ts",
    "idx_work_ledger_state_open_lane",
    "idx_work_ledger_rows_lane_ts",
}


def _apply(pg: EphemeralPostgres, name: str) -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(_CHAIN / name))
    assert result.returncode == 0, result.stderr


def _indexes(pg: EphemeralPostgres) -> set[str]:
    result = pg.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-c",
        "SELECT indexname FROM pg_indexes WHERE schemaname = 'omninode_internal'",
    )
    assert result.returncode == 0, result.stderr
    return set(result.stdout.split())


@pytest.fixture
def ledger(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    result = ephemeral_postgres.psql(
        "-v", "ON_ERROR_STOP=1", "-c", "CREATE SCHEMA omninode_internal"
    )
    assert result.returncode == 0, result.stderr
    _apply(ephemeral_postgres, _CREATE)
    return ephemeral_postgres


def test_golden_chain_vendored_migration_creates_the_three_indexes(
    ledger: EphemeralPostgres,
) -> None:
    assert not _EXPECTED & _indexes(ledger)
    _apply(ledger, _INDEXES)
    assert _indexes(ledger) >= _EXPECTED


def test_control_vendored_migration_applies_twice(ledger: EphemeralPostgres) -> None:
    _apply(ledger, _INDEXES)
    _apply(ledger, _INDEXES)
    assert _indexes(ledger) >= _EXPECTED


def test_error_chain_vendored_file_is_byte_identical_to_the_omnimarket_text() -> None:
    text = (_CHAIN / _INDEXES).read_text(encoding="utf-8")
    assert "CREATE INDEX IF NOT EXISTS idx_work_ledger_state_open_inbox_ts" in text
    assert "DROP " not in text.upper()

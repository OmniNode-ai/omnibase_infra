# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Vendored work_ledger_latest pr subject migration (OMN-27462).

omnimarket's Sibling Release Compatibility Gate refuses its work_ledger_latest pr subject migration until
this repository vendors it. The proof applies the vendored file through psql, the
production apply path, on a throwaway cluster.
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
_PR_SUBJECT = "0015_work_ledger_latest_pr_subject.sql"
_LATEST = "0011_work_ledger_latest.sql"


def _sql(pg: EphemeralPostgres, sql: str) -> str:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-At", "-c", sql)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _apply(pg: EphemeralPostgres, name: str) -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(_CHAIN / name))
    assert result.returncode == 0, result.stderr


@pytest.fixture
def ledger(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    _sql(
        ephemeral_postgres,
        "CREATE SCHEMA omninode_internal; "
        "CREATE TABLE omninode_internal.work_ledger_rows "
        "(row_id text PRIMARY KEY, row_type text, row_ts timestamptz, "
        "row_lane text, tickets jsonb, raw_row text); "
        "INSERT INTO omninode_internal.work_ledger_rows VALUES "
        "('old', 'CLAIM', '2026-12-13T01:00:00Z', 'lane-a', '[\"OMN-1\"]', "
        "'2026-12-13T01:00:00Z | CLAIM | lane=lane-a | pr=omnimarket#7727 | x'), "
        "('new', 'CLAIM', '2026-12-13T02:00:00Z', 'lane-b', '[\"OMN-1\"]', "
        "'2026-12-13T02:00:00Z | CLAIM | lane=lane-b | pr=omnimarket#7727 | x'), "
        "('full', 'MSG', '2026-12-13T03:00:00Z', 'lane-a', '[]', "
        "'2026-12-13T03:00:00Z | MSG | pr=OmniNode-ai/omnimarket#7727 | x'), "
        "('none', 'CLAIM', '2026-12-13T04:00:00Z', 'lane-a', '[]', "
        "'2026-12-13T04:00:00Z | CLAIM | pr=none | x')",
    )
    _apply(ephemeral_postgres, _LATEST)
    return ephemeral_postgres


_PR_INSERT = (
    "INSERT INTO omninode_internal.work_ledger_latest "
    "(subject_kind, subject, row_type, row_id, at, projected_at) "
    "VALUES ('pr', 'r#1', 'CLAIM', 'x', now(), now())"
)


def test_ledger_pr_subject_vendor_admits_the_pr_kind(ledger: EphemeralPostgres) -> None:
    refused = ledger.psql("-v", "ON_ERROR_STOP=1", "-c", _PR_INSERT)
    assert refused.returncode != 0
    assert "work_ledger_latest_subject_kind" in refused.stderr
    _apply(ledger, _PR_SUBJECT)
    _sql(ledger, _PR_INSERT)


def test_ledger_pr_subject_vendor_backfills_newest_row_per_pr(
    ledger: EphemeralPostgres,
) -> None:
    _apply(ledger, _PR_SUBJECT)
    assert (
        _sql(
            ledger,
            "SELECT subject || ':' || row_type || ':' || row_id "
            "FROM omninode_internal.work_ledger_latest "
            "WHERE subject_kind='pr' ORDER BY subject, row_type",
        )
        == "OmniNode-ai/omnimarket#7727:MSG:full\nomnimarket#7727:CLAIM:new"
    )


def test_ledger_pr_subject_vendor_applies_twice(ledger: EphemeralPostgres) -> None:
    _apply(ledger, _PR_SUBJECT)
    count = "SELECT count(*) FROM omninode_internal.work_ledger_latest"
    first = _sql(ledger, count)
    _apply(ledger, _PR_SUBJECT)
    assert _sql(ledger, count) == first

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Live-apply proof for the vendored Claude budget counter (OMN-27099).

The real vendored SQL is driven through ``psql`` into an empty database, twice.
What must hold afterwards: one row, and a runtime role that can lock and update
it, cannot add a second one and cannot delete it, because a counter that can be
emptied is not a limit.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import psycopg2
import psycopg2.errors
import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.ephemeral_pg]

_CHAIN = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/nodes/node_claude_review_budget_admission_effect"
)
_LOCK = (
    "SELECT state FROM omninode_internal.claude_review_budget_authority "
    "WHERE singleton FOR UPDATE"
)
_TOUCH = (
    "UPDATE omninode_internal.claude_review_budget_authority "
    "SET updated_at = now() WHERE singleton"
)
_SECOND_ROW = (
    "INSERT INTO omninode_internal.claude_review_budget_authority (singleton) "
    "VALUES (TRUE)"
)
_EMPTY = "DELETE FROM omninode_internal.claude_review_budget_authority"


@pytest.fixture
def applied(
    ephemeral_postgres: EphemeralPostgres,
) -> Iterator[psycopg2.extensions.connection]:
    provisioned = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE SCHEMA omninode_internal; CREATE ROLE omninode_runtime NOLOGIN;",
    )
    assert provisioned.returncode == 0, provisioned.stderr
    migrations = sorted(_CHAIN.glob("*.sql"))
    assert len(migrations) == 2
    for migration in [*migrations, *migrations]:
        result = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
        assert result.returncode == 0, f"{migration.name}: {result.stderr}"
    conn = ephemeral_postgres.connect()
    try:
        yield conn
    finally:
        conn.close()


def test_claude_budget_runtime_role_locks_and_updates_the_one_row(
    applied: psycopg2.extensions.connection,
) -> None:
    with applied.cursor() as cur:
        cur.execute("SET ROLE omninode_runtime")
        cur.execute(_LOCK)
        assert cur.fetchall() == [({},)]
        cur.execute(_TOUCH)
        assert cur.rowcount == 1


@pytest.mark.parametrize(
    ("statement", "refusal"),
    [
        (
            _SECOND_ROW,
            psycopg2.errors.UniqueViolation,
        ),
        (_EMPTY, psycopg2.errors.InsufficientPrivilege),
    ],
    ids=["second-row", "delete"],
)
def test_claude_budget_runtime_role_cannot_add_or_remove_the_row(
    applied: psycopg2.extensions.connection,
    statement: str,
    refusal: type[psycopg2.Error],
) -> None:
    with applied.cursor() as cur:
        cur.execute("SET ROLE omninode_runtime")
        with pytest.raises(refusal):
            cur.execute(statement)

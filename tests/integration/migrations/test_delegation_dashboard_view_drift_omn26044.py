# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""node_projection_delegation 0010 applies over drifted dashboard views (OMN-26044).

The staging migration Job stopped at 0010 with ``cannot drop columns from
view``: the database already held the four dashboard views in a later, wider
shape while its ledger (``public.node_schema_migrations``) did not record 0010.
0009b was meant to clear that state but only reads
``platform_catalog.schema_migrations``, which the Job never writes.

These proofs replay the Job's own loop on a real Postgres: every file in the
node directory up to and including 0010, in sorted order, applied with
``psql -v ON_ERROR_STOP=1 -f`` and skipped when its id is already in
``node_schema_migrations``, then recorded there.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from psycopg2 import sql

from tests.integration.migrations.conftest import EphemeralPostgres

_NODE = "node_projection_delegation"
_NODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / _NODE
)
_0010 = _NODE_DIR / "0010_create_delegation_dashboard_projection_views.sql"
_0016 = _NODE_DIR / "0016_delegation_quality_bar_evidence.sql"
_TABLE_FILES = (
    _NODE_DIR / "0007_delegation_events.sql",
    _NODE_DIR / "0008_generation_events.sql",
    _NODE_DIR / "0009a_delegation_events_legacy_schema_reconcile.sql",
    _NODE_DIR / "0009_delegate_skill_projection_metrics.sql",
)
_VIEWS = (
    "projection_delegation_summary",
    "projection_delegation_model_routing",
    "projection_delegation_quality_gate",
    "projection_delegation_token_usage",
)

# The DDL the deploy-time Job issues before its node loop.
_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS node_schema_migrations (
  version     TEXT PRIMARY KEY,
  applied_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  checksum    TEXT NOT NULL DEFAULT ''
);
"""


def _version(path: Path) -> str:
    return f"node:{_NODE}:{path.name}"


def _rows(
    pg: EphemeralPostgres,
    statement: str | sql.Composable,
    params: tuple[str, ...] = (),
    dbname: str = "postgres",
) -> list[str]:
    conn = pg.connect(dbname=dbname)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(statement, params)
            if cur.description is None:
                return []
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()


def _apply_file(pg: EphemeralPostgres, path: Path, dbname: str = "postgres") -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(path), dbname=dbname)
    assert result.returncode == 0, f"{path.name} failed:\n{result.stderr}"


def _record(pg: EphemeralPostgres, path: Path, dbname: str = "postgres") -> None:
    _rows(
        pg,
        "INSERT INTO node_schema_migrations (version) VALUES (%s) "
        "ON CONFLICT DO NOTHING",
        (_version(path),),
        dbname,
    )


def _job_through_0010(pg: EphemeralPostgres, dbname: str = "postgres") -> None:
    """The Job's loop over this node directory, stopped after 0010."""
    applied = set(
        _rows(pg, "SELECT version FROM node_schema_migrations", dbname=dbname)
    )
    for path in sorted(_NODE_DIR.glob("*.sql")):
        if path.name > _0010.name:
            break
        if _version(path) in applied:
            continue
        _apply_file(pg, path, dbname)
        _record(pg, path, dbname)


def _columns(pg: EphemeralPostgres, view: str, dbname: str = "postgres") -> list[str]:
    return _rows(
        pg,
        "SELECT attname FROM pg_attribute WHERE attrelid = to_regclass(%s) "
        "AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
        (f"public.{view}",),
        dbname,
    )


def _tables_and_ledger(pg: EphemeralPostgres, dbname: str = "postgres") -> None:
    _rows(pg, _LEDGER_DDL, dbname=dbname)
    for path in _TABLE_FILES:
        _apply_file(pg, path, dbname)
        _record(pg, path, dbname)


@pytest.fixture
def shapes(ephemeral_postgres: EphemeralPostgres) -> dict[str, list[str]]:
    """Each view's columns as 0010 alone creates them, on a fresh database."""
    _rows(ephemeral_postgres, "CREATE DATABASE fresh_0010")
    _tables_and_ledger(ephemeral_postgres, "fresh_0010")
    _apply_file(ephemeral_postgres, _0010, "fresh_0010")
    return {view: _columns(ephemeral_postgres, view, "fresh_0010") for view in _VIEWS}


@pytest.mark.integration
def test_fresh_database_reaches_0010(
    ephemeral_postgres: EphemeralPostgres, shapes: dict[str, list[str]]
) -> None:
    _rows(ephemeral_postgres, _LEDGER_DDL)
    _job_through_0010(ephemeral_postgres)
    for view in _VIEWS:
        assert _columns(ephemeral_postgres, view) == shapes[view]


@pytest.mark.integration
def test_0010_applies_over_views_a_later_migration_widened(
    ephemeral_postgres: EphemeralPostgres, shapes: dict[str, list[str]]
) -> None:
    """The dev-drifted state: views at a later shape, 0010 not in the ledger."""
    _tables_and_ledger(ephemeral_postgres)
    _apply_file(ephemeral_postgres, _0010)
    _apply_file(ephemeral_postgres, _0016)
    assert len(
        _columns(ephemeral_postgres, "projection_delegation_quality_gate")
    ) > len(shapes["projection_delegation_quality_gate"])

    _job_through_0010(ephemeral_postgres)

    for view in _VIEWS:
        assert _columns(ephemeral_postgres, view) == shapes[view]


@pytest.mark.integration
def test_0010_applies_over_views_with_appended_columns_and_an_empty_ledger(
    ephemeral_postgres: EphemeralPostgres, shapes: dict[str, list[str]]
) -> None:
    """The staging state: views carry columns appended after 0010, no node rows."""
    for path in (*_TABLE_FILES, _0010):
        _apply_file(ephemeral_postgres, path)
    for view in _VIEWS:
        (body,) = _rows(
            ephemeral_postgres,
            "SELECT pg_get_viewdef(to_regclass(%s))",
            (f"public.{view}",),
        )
        _rows(
            ephemeral_postgres,
            sql.SQL(
                "CREATE OR REPLACE VIEW public.{} AS SELECT drifted.*, "
                "NULL::uuid AS appended_later FROM ({}) drifted"
            ).format(sql.Identifier(view), sql.SQL(body.rstrip().rstrip(";"))),
        )
    _rows(ephemeral_postgres, _LEDGER_DDL)

    _job_through_0010(ephemeral_postgres)

    for view in _VIEWS:
        assert _columns(ephemeral_postgres, view) == shapes[view]


@pytest.mark.integration
def test_recorded_0010_leaves_the_later_shape_alone(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _tables_and_ledger(ephemeral_postgres)
    for path in (_0010, _0016):
        _apply_file(ephemeral_postgres, path)
        _record(ephemeral_postgres, path)
    before = {view: _columns(ephemeral_postgres, view) for view in _VIEWS}

    for path in sorted(_NODE_DIR.glob("0009*.sql")):
        _apply_file(ephemeral_postgres, path)

    assert {view: _columns(ephemeral_postgres, view) for view in _VIEWS} == before


@pytest.mark.integration
def test_0010_recorded_only_in_the_canonical_ledger_is_respected(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _tables_and_ledger(ephemeral_postgres)
    for path in (_0010, _0016):
        _apply_file(ephemeral_postgres, path)
    _rows(ephemeral_postgres, "DROP TABLE node_schema_migrations")
    _rows(
        ephemeral_postgres,
        "CREATE SCHEMA platform_catalog; "
        "CREATE TABLE platform_catalog.schema_migrations "
        "(migration_stream TEXT NOT NULL, version TEXT NOT NULL)",
    )
    _rows(
        ephemeral_postgres,
        "INSERT INTO platform_catalog.schema_migrations VALUES (%s, %s)",
        (f"node:{_NODE}", _version(_0010)),
    )
    before = {view: _columns(ephemeral_postgres, view) for view in _VIEWS}

    for path in sorted(_NODE_DIR.glob("0009*.sql")):
        _apply_file(ephemeral_postgres, path)

    assert {view: _columns(ephemeral_postgres, view) for view in _VIEWS} == before


@pytest.mark.integration
def test_no_readable_ledger_leaves_the_views_alone(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    for path in (*_TABLE_FILES, _0010, _0016):
        _apply_file(ephemeral_postgres, path)
    before = {view: _columns(ephemeral_postgres, view) for view in _VIEWS}

    for path in sorted(_NODE_DIR.glob("0009*.sql")):
        _apply_file(ephemeral_postgres, path)

    assert {view: _columns(ephemeral_postgres, view) for view in _VIEWS} == before


@pytest.mark.integration
def test_a_dependent_view_is_refused_by_name_and_nothing_is_dropped(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _tables_and_ledger(ephemeral_postgres)
    for path in (_0010, _0016):
        _apply_file(ephemeral_postgres, path)
    _rows(
        ephemeral_postgres,
        "CREATE VIEW public.omn26044_reader AS "
        "SELECT * FROM public.projection_delegation_summary",
    )

    result = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-f",
        str(_NODE_DIR / "0009c_reset_drifted_delegation_dashboard_views.sql"),
    )

    assert result.returncode != 0
    assert "omn26044_reader" in result.stderr
    assert "never uses CASCADE" in result.stderr
    for view in _VIEWS:
        assert _rows(
            ephemeral_postgres, "SELECT to_regclass(%s)", (f"public.{view}",)
        ) == [view]

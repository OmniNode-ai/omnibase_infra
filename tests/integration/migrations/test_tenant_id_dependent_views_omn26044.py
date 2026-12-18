# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The pending node set applies over views that read delegation_events.tenant_id (OMN-26044).

After 0009c cleared 0010, the staging migration Job stopped at
node_projection_delegation 0037 with ``cannot alter type of a column used by a
view or rule``: projection_cost_savings_overview (node_projection_savings) read
``delegation_events.tenant_id`` while 0037 retypes it from text to uuid. Staging
held the savings views in a later shape with no node_projection_savings row in
``node_schema_migrations``, so once 0037 passed, 078 stopped next on ``cannot
drop columns from view``.

0036a drops the views that read the column, only when 0037 is about to retype
it and the views' own creating migrations are pending; 075a resets the savings
views whose creating migrations are not recorded. These proofs replay the Job's
own loop over both directories on a real Postgres: sorted files, the operator
fence the k8s Job applies, ``psql -v ON_ERROR_STOP=1 -f``, skip what
``node_schema_migrations`` records, record what applies.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

_FORWARD = Path(__file__).resolve().parents[3] / "docker" / "migrations" / "forward"
_NODES = _FORWARD / "nodes"
_DELEGATION = "node_projection_delegation"
_SAVINGS = "node_projection_savings"
_0036A = _NODES / _DELEGATION / "0036a_drop_tenant_id_dependent_views_before_0037.sql"
_075A = _NODES / _SAVINGS / "075a_reset_drifted_savings_views_before_076.sql"
_0037 = "0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql"
_SAVINGS_VIEWS = (
    "projection_delegation_savings",
    "projection_cost_savings_overview",
    "projection_delegation_savings_series",
)
# The fence the k8s db-migrate Job applies: the manifest, less the ids the Job
# releases (K8S_OMN15683_RELEASED and K8S_OMN14894_RELEASED in its script).
_RELEASED = {
    f"node:{_DELEGATION}:{_0037}",
    f"node:{_DELEGATION}:0041_delegation_budget_state_rls_tenant_isolation.sql",
}
_FENCED = (
    set(
        re.findall(
            r'^\s*-\s*id:\s*"([^"]*)"',
            (_FORWARD / "fenced-node-migrations.yaml").read_text(),
            re.MULTILINE,
        )
    )
    - _RELEASED
)
_ROLES = (
    "omninode_runtime",
    "tenant_projection_writer",
    "app_dashboard",
    "role_omnidash",
    "role_omninode_owner",
)
# The DDL the deploy-time Job issues before its node loop, plus the schema the
# flat corpus provisions (098_create_omninode_internal_schema.sql).
_LEDGER_DDL = """
CREATE SCHEMA IF NOT EXISTS omninode_internal;
CREATE TABLE IF NOT EXISTS node_schema_migrations (
  version     TEXT PRIMARY KEY,
  applied_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  checksum    TEXT NOT NULL DEFAULT ''
);
"""


class _Db:
    """One database on the ephemeral cluster."""

    def __init__(self, pg: EphemeralPostgres, name: str = "postgres") -> None:
        self.pg = pg
        self.name = name

    def psql(self, *args: str) -> subprocess.CompletedProcess[str]:
        return self.pg.psql(*args, dbname=self.name)


def _version(path: Path) -> str:
    return f"node:{path.parent.name}:{path.name}"


def _files(node: str, *, without: tuple[Path, ...] = ()) -> list[Path]:
    return [
        path
        for path in sorted((_NODES / node).glob("*.sql"))
        if path not in without and _version(path) not in _FENCED
    ]


def _rows(db: _Db, statement: str, params: tuple[str, ...] = ()) -> list[str]:
    conn = db.pg.connect(dbname=db.name)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(statement, params)
            if cur.description is None:
                return []
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()


def _apply(db: _Db, path: Path) -> None:
    result = db.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))
    assert result.returncode == 0, f"{path.name} failed:\n{result.stderr}"


def _record(db: _Db, path: Path) -> None:
    _rows(
        db,
        "INSERT INTO node_schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
        (_version(path),),
    )


def _job(db: _Db, *, without: tuple[Path, ...] = ()) -> None:
    """The Job's node loop over the delegation and savings directories."""
    applied = set(_rows(db, "SELECT version FROM node_schema_migrations"))
    for node in (_DELEGATION, _SAVINGS):
        for path in _files(node, without=without):
            if _version(path) in applied:
                continue
            _apply(db, path)
            _record(db, path)


def _tenant_id_type(db: _Db) -> str:
    (column_type,) = _rows(
        db,
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = 'public.delegation_events'::regclass AND attname = 'tenant_id'",
    )
    return column_type


def _tenant_id_readers(db: _Db) -> list[str]:
    return _rows(
        db,
        "SELECT DISTINCT reader.relname FROM pg_depend dep "
        "JOIN pg_rewrite rewrite ON rewrite.oid = dep.objid "
        "JOIN pg_class reader ON reader.oid = rewrite.ev_class "
        "JOIN pg_attribute attribute ON attribute.attrelid = dep.refobjid "
        "AND attribute.attnum = dep.refobjsubid "
        "WHERE dep.refobjid = 'public.delegation_events'::regclass "
        "AND attribute.attname = 'tenant_id' AND reader.oid <> dep.refobjid "
        "ORDER BY 1",
    )


def _view_definitions(db: _Db) -> dict[str, str]:
    return {
        view: _rows(db, "SELECT pg_get_viewdef(to_regclass(%s))", (f"public.{view}",))[
            0
        ]
        for view in _SAVINGS_VIEWS
    }


def _columns(db: _Db, view: str) -> list[str]:
    return _rows(
        db,
        "SELECT attname || ':' || format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped "
        "ORDER BY attnum",
        (f"public.{view}",),
    )


def _staging_state(db: _Db) -> None:
    """Staging on 2026-12-17: delegation recorded through 0035 with tenant_id
    still text, and the savings views in a later shape that reads it, with no
    savings row in the ledger."""
    _rows(db, _LEDGER_DDL)
    for path in _files(_DELEGATION, without=(_0036A,)):
        if path.name >= "0036":
            break
        _apply(db, path)
        _record(db, path)
    for path in _files(_SAVINGS, without=(_075A,)):
        if path.name >= "102":
            break
        _apply(db, path)
    assert _tenant_id_type(db) == "text"
    assert _tenant_id_readers(db) == sorted(_SAVINGS_VIEWS)


def _savings_drift_state(db: _Db) -> None:
    """The delegation chain recorded and tenant_id already uuid, the savings
    views at their latest shape, no savings row in the ledger: the savings
    views 076..078 meet once 0037 has passed."""
    _rows(db, _LEDGER_DDL)
    for path in _files(_DELEGATION):
        _apply(db, path)
        _record(db, path)
    for path in _files(_SAVINGS, without=(_075A,)):
        _apply(db, path)
    assert _tenant_id_type(db) == "uuid"


@pytest.fixture
def cluster(ephemeral_postgres: EphemeralPostgres) -> _Db:
    """The cluster's default database, with the roles the two directories grant to."""
    db = _Db(ephemeral_postgres)
    for role in _ROLES:
        _rows(db, f"CREATE ROLE {role} NOLOGIN")
    return db


@pytest.fixture
def fresh_shapes(cluster: _Db) -> dict[str, list[str]]:
    """Each savings view's columns after the whole loop on a fresh database."""
    _rows(cluster, "CREATE DATABASE omn26044_fresh_reference")
    reference = _Db(cluster.pg, "omn26044_fresh_reference")
    _rows(reference, _LEDGER_DDL)
    _job(reference)
    return {view: _columns(reference, view) for view in _SAVINGS_VIEWS}


@pytest.mark.integration
def test_staging_state_applies_the_whole_pending_set(
    cluster: _Db, fresh_shapes: dict[str, list[str]]
) -> None:
    _staging_state(cluster)

    _job(cluster)

    assert _tenant_id_type(cluster) == "uuid"
    recorded = set(_rows(cluster, "SELECT version FROM node_schema_migrations"))
    expected = {
        _version(path) for node in (_DELEGATION, _SAVINGS) for path in _files(node)
    }
    assert expected <= recorded
    for view in _SAVINGS_VIEWS:
        assert _columns(cluster, view) == fresh_shapes[view]


@pytest.mark.integration
def test_without_0036a_the_staging_state_stops_at_0037(cluster: _Db) -> None:
    """Red first: the staging Job's own failure, reproduced."""
    _staging_state(cluster)

    with pytest.raises(AssertionError) as failure:
        _job(cluster, without=(_0036A,))

    assert _0037 in str(failure.value)
    assert "cannot alter type of a column used by a view or rule" in str(failure.value)


@pytest.mark.integration
def test_without_075a_savings_views_in_a_later_shape_stop_the_savings_chain(
    cluster: _Db,
) -> None:
    """Red first: past 0037, the savings views' later shape stops 076..078."""
    _savings_drift_state(cluster)

    with pytest.raises(AssertionError) as failure:
        _job(cluster, without=(_075A,))

    assert "_projection_view.sql failed" in str(failure.value)
    assert "cannot drop columns from view" in str(failure.value)


@pytest.mark.integration
def test_075a_resets_savings_views_in_a_later_shape(
    cluster: _Db, fresh_shapes: dict[str, list[str]]
) -> None:
    _savings_drift_state(cluster)

    _job(cluster)

    for view in _SAVINGS_VIEWS:
        assert _columns(cluster, view) == fresh_shapes[view]


@pytest.mark.integration
def test_fresh_database_applies_the_whole_set(cluster: _Db) -> None:
    _rows(cluster, _LEDGER_DDL)

    _job(cluster)

    assert _tenant_id_type(cluster) == "uuid"
    recorded = set(_rows(cluster, "SELECT version FROM node_schema_migrations"))
    expected = {
        _version(path) for node in (_DELEGATION, _SAVINGS) for path in _files(node)
    }
    assert recorded == expected


@pytest.mark.integration
def test_dev_state_is_left_alone(cluster: _Db) -> None:
    """Cloud dev: the whole chain recorded before 0036a and 075a existed."""
    _rows(cluster, _LEDGER_DDL)
    _job(cluster, without=(_0036A, _075A))
    before = _view_definitions(cluster)

    _job(cluster)

    assert _view_definitions(cluster) == before
    recorded = set(_rows(cluster, "SELECT version FROM node_schema_migrations"))
    assert {_version(_0036A), _version(_075A)} <= recorded


@pytest.mark.integration
def test_0036a_refuses_an_unknown_reader_by_name_and_drops_nothing(
    cluster: _Db,
) -> None:
    _staging_state(cluster)
    _rows(
        cluster,
        "CREATE VIEW public.omn26044_tenant_reader AS "
        "SELECT tenant_id FROM public.delegation_events",
    )

    result = cluster.psql("-v", "ON_ERROR_STOP=1", "-f", str(_0036A))

    assert result.returncode != 0
    assert "omn26044_tenant_reader" in result.stderr
    assert "never uses CASCADE" in result.stderr
    assert _tenant_id_readers(cluster) == sorted(
        (*_SAVINGS_VIEWS, "omn26044_tenant_reader")
    )


@pytest.mark.integration
def test_0036a_refuses_a_view_whose_creating_migration_is_recorded(
    cluster: _Db,
) -> None:
    _staging_state(cluster)
    _record(
        cluster,
        _NODES / _SAVINGS / "077_create_cost_savings_overview_projection_view.sql",
    )

    result = cluster.psql("-v", "ON_ERROR_STOP=1", "-f", str(_0036A))

    assert result.returncode != 0
    assert "projection_cost_savings_overview" in result.stderr
    assert _tenant_id_readers(cluster) == sorted(_SAVINGS_VIEWS)


@pytest.mark.integration
def test_0036a_without_a_readable_ledger_changes_nothing(cluster: _Db) -> None:
    _staging_state(cluster)
    _rows(cluster, "DROP TABLE node_schema_migrations")

    _apply(cluster, _0036A)

    assert _tenant_id_readers(cluster) == sorted(_SAVINGS_VIEWS)


@pytest.mark.integration
def test_075a_refuses_an_outside_reader_by_name_and_drops_nothing(cluster: _Db) -> None:
    _savings_drift_state(cluster)
    _rows(
        cluster,
        "CREATE VIEW public.omn26044_savings_reader AS "
        "SELECT * FROM public.projection_delegation_savings_series",
    )

    result = cluster.psql("-v", "ON_ERROR_STOP=1", "-f", str(_075A))

    assert result.returncode != 0
    assert "omn26044_savings_reader" in result.stderr
    assert "never uses CASCADE" in result.stderr
    for view in _SAVINGS_VIEWS:
        assert _rows(cluster, "SELECT to_regclass(%s)", (f"public.{view}",)) == [view]

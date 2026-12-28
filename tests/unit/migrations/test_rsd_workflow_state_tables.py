# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Migration 121 on a real PostgreSQL: the two RSD workflow state tables (OMN-28444).

The lab fill (keyed on ``plan_unit_key``) and the function-writing workflow
(keyed on ``job_key``) each get one ``state_io`` table. The rows are written by
the runtime's own ``StateStoreAdapter``, as the runtime's database role.
"""

from __future__ import annotations

import json
from pathlib import Path

import asyncpg
import pytest

from omnibase_infra.errors.repository import RepositoryExecutionError
from omnibase_infra.runtime.state_io.state_store_adapter import StateStoreAdapter
from tests.integration.migrations.conftest import (
    EphemeralPostgres,
    ephemeral_postgres,
)

__all__ = ["ephemeral_postgres"]

pytestmark = [pytest.mark.serial, pytest.mark.timeout(600)]

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATION = (
    REPO_ROOT / "docker/migrations/forward/121_create_rsd_workflow_state_tables.sql"
)
EXEMPLAR = REPO_ROOT / "docker/migrations/forward/118_create_work_state_panel_state.sql"
EXEMPLAR_TABLE = "work_state_panel_state"
EXEMPLAR_KEY = "projector"
RUNTIME_ROLE = "role_omnibase_infra"
OTHER_ROLE = "rsd_no_grant"
TABLES = (
    ("lab_fill_workflow_state", "plan_unit_key"),
    ("function_generation_workflow_state", "job_key"),
)
SHARED_COLUMNS = {
    "tenant_id": ("text", "NO"),
    "state": ("text", "NO"),
    "in_flight": ("boolean", "NO"),
    "payload": ("jsonb", "NO"),
    "version": ("integer", "NO"),
    "pending_emissions": ("jsonb", "YES"),
    "publish_attempts": ("integer", "NO"),
    "created_at": ("timestamp with time zone", "NO"),
    "updated_at": ("timestamp with time zone", "NO"),
}


@pytest.fixture
def cluster(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    """A throwaway cluster holding the runtime role and a role with no grant."""
    for role in (RUNTIME_ROLE, OTHER_ROLE):
        _query(ephemeral_postgres, f"CREATE ROLE {role} LOGIN")
    return ephemeral_postgres


def _query(
    cluster: EphemeralPostgres, statement: str, *params: str
) -> list[tuple[object, ...]]:
    conn = cluster.connect()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(statement, params or None)
            return list(cur.fetchall()) if cur.description else []
    finally:
        conn.close()


def _apply(cluster: EphemeralPostgres, migration: Path = MIGRATION) -> None:
    result = cluster.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
    assert result.returncode == 0, result.stderr


def _catalog(cluster: EphemeralPostgres, table: str) -> dict[str, object]:
    columns = _query(
        cluster,
        "SELECT column_name, data_type, is_nullable, column_default "
        "FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s",
        table,
    )
    return {
        "columns": {row[0]: (row[1], row[2]) for row in columns},
        "defaults": {row[0]: row[3] for row in columns},
        "key": _query(
            cluster,
            "SELECT a.attname FROM pg_index i JOIN pg_attribute a "
            "ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) "
            "WHERE i.indrelid = %s::regclass AND i.indisprimary",
            f"public.{table}",
        ),
        "indexes": _query(
            cluster,
            "SELECT indexname, indexdef FROM pg_indexes "
            "WHERE tablename = %s ORDER BY indexname",
            table,
        ),
        "triggers": _query(
            cluster,
            "SELECT pg_get_triggerdef(oid) FROM pg_trigger "
            "WHERE tgrelid = %s::regclass AND NOT tgisinternal",
            f"public.{table}",
        ),
    }


def _shape_faults(cluster: EphemeralPostgres, table: str, key: str) -> list[str]:
    """Every way ``table`` differs from the state_io shape, each one named."""
    catalog = _catalog(cluster, table)
    columns = catalog["columns"]
    assert isinstance(columns, dict)
    expected = {key: ("text", "NO"), **SHARED_COLUMNS}
    faults = [
        f"{table}: column {name} is {columns.get(name)}, expected {expected.get(name)}"
        for name in sorted(set(expected) | set(columns))
        if columns.get(name) != expected.get(name)
    ]
    if catalog["key"] != [(key,)]:
        faults.append(f"{table}: primary key is {catalog['key']}, expected {key}")
    defaults = catalog["defaults"]
    indexes = catalog["indexes"]
    triggers = catalog["triggers"]
    assert isinstance(defaults, dict)
    assert isinstance(indexes, list)
    assert isinstance(triggers, list)

    # Index, trigger and default definitions must be the exemplar's, renamed.
    exemplar = _catalog(cluster, EXEMPLAR_TABLE)

    def renamed(value: object) -> str:
        return str(value).replace(EXEMPLAR_TABLE, table).replace(EXEMPLAR_KEY, key)

    for part, found in (("indexes", indexes), ("triggers", triggers)):
        wanted = exemplar[part]
        assert isinstance(wanted, list)
        if sorted(map(str, found)) != sorted(map(renamed, wanted)):
            faults.append(f"{table}: {part} differ from the exemplar: {found}")
    wanted_defaults = exemplar["defaults"]
    assert isinstance(wanted_defaults, dict)
    for name, default in wanted_defaults.items():
        column = renamed(name)
        if column in defaults and defaults[column] != default:
            faults.append(f"{table}: default of {column} is {defaults[column]}")
    return faults


def test_tables_have_the_state_io_shape(cluster: EphemeralPostgres) -> None:
    _apply(cluster, EXEMPLAR)
    _apply(cluster)
    first = {table: _catalog(cluster, table) for table, _ in TABLES}
    for table, key in TABLES:
        assert _shape_faults(cluster, table, key) == []
    _apply(cluster)
    assert {table: _catalog(cluster, table) for table, _ in TABLES} == first


def test_the_shape_check_names_a_missing_version_column(
    cluster: EphemeralPostgres, tmp_path: Path
) -> None:
    """Planted fault: the check is not vacuous."""
    text = MIGRATION.read_text(encoding="utf-8")
    line = "    version           INTEGER NOT NULL DEFAULT 0,\n"
    assert text.count(line) == len(TABLES)
    faulty = tmp_path / "no_version.sql"
    faulty.write_text(text.replace(line, ""), encoding="utf-8")
    _apply(cluster, EXEMPLAR)
    _apply(cluster, faulty)
    for table, key in TABLES:
        assert _shape_faults(cluster, table, key) == [
            f"{table}: column version is None, expected ('integer', 'NO')"
        ]


def _writer(
    cluster: EphemeralPostgres, role: str, table: str, key: str
) -> StateStoreAdapter:
    async def pool() -> asyncpg.Pool:
        return await asyncpg.create_pool(
            host=cluster.socket_dir,
            port=cluster.port,
            user=role,
            database="postgres",
            min_size=1,
            max_size=2,
        )

    return StateStoreAdapter("", table=table, key_column=key, pool_factory=pool)


@pytest.mark.parametrize(("table", "key"), TABLES)
async def test_runtime_role_can_write(
    cluster: EphemeralPostgres, table: str, key: str
) -> None:
    _apply(cluster)
    row = {"tenant_id": "", "state": "", "in_flight": False}
    runtime = _writer(cluster, RUNTIME_ROLE, table, key)
    try:
        assert await runtime.seed("k1", payload_json='{"n": 0}', **row) is True
        first = await runtime.load("k1")
        won = await runtime.cas_update(
            "k1", payload_json='{"n": 1}', expected_version=0, **row
        )
        stale = await runtime.cas_update(
            "k1", payload_json='{"n": 9}', expected_version=0, **row
        )
        last = await runtime.load("k1")
    finally:
        await runtime.close()
    assert first is not None
    assert (json.loads(first[0]), first[1]) == ({"n": 0}, 0)
    assert (won, stale) == (1, 0)
    assert last is not None
    assert (json.loads(last[0]), last[1]) == ({"n": 1}, 1)

    outsider = _writer(cluster, OTHER_ROLE, table, key)
    try:
        with pytest.raises(RepositoryExecutionError) as read:
            await outsider.load("k1")
        with pytest.raises(RepositoryExecutionError) as write:
            await outsider.seed("k2", payload_json="{}", **row)
    finally:
        await outsider.close()
    for refused in (read, write):
        assert isinstance(refused.value.__cause__, asyncpg.InsufficientPrivilegeError)


@pytest.mark.parametrize(("table", "key"), TABLES)
async def test_a_new_writer_reads_the_row_and_an_old_version_is_refused(
    cluster: EphemeralPostgres, table: str, key: str
) -> None:
    """What a restarted pod does: a fresh adapter and pool over the stored row."""
    _apply(cluster)
    row = {"tenant_id": "", "state": "", "in_flight": False}
    before = _writer(cluster, RUNTIME_ROLE, table, key)
    try:
        await before.seed("k1", payload_json='{"n": 0}', **row)
        await before.cas_update(
            "k1", payload_json='{"n": 1}', expected_version=0, **row
        )
    finally:
        await before.close()

    after = _writer(cluster, RUNTIME_ROLE, table, key)
    try:
        read_back = await after.load("k1")
        stale = await after.cas_update(
            "k1", payload_json='{"n": 9}', expected_version=0, **row
        )
        unchanged = await after.load("k1")
    finally:
        await after.close()
    assert read_back is not None
    assert (json.loads(read_back[0]), read_back[1]) == ({"n": 1}, 1)
    assert stale == 0
    assert unchanged == read_back

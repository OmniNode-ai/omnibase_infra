# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28737: one account's computers stay out of another account's reach, on a real Postgres.

Realistic failure modes:
1. The writer forgets the account in a statement, and one account's list is
   read, changed or emptied for another.
2. The writer runs with no account set and sees or writes every row.
3. A second run of the migrations drops rows or fails.
4. The writer can delete rows, which the plan does not give it.
5. The dashboard's reader reads another account's rows, reads with no account
   set, or can write.
6. The reader's grant is applied without its role and says nothing useful.
7. The reader's grant gives a right on anything else, the schema included: two
   runs at once on one server then collide. Migration 097 grants the schema.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import psycopg2
import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_NODE = (
    Path(__file__).resolve().parents[3]
    / "docker/migrations/forward/nodes/node_projection_tenant_credentials"
)
_MIGRATIONS = (
    _NODE / "0012_create_tenant_computer_providers.sql",
    _NODE / "005_grant_tenant_projection_writer_tenant_computer_providers.sql",
    _NODE / "0013_grant_app_dashboard_select_tenant_computer_providers.sql",
)
_READ_GRANT = _MIGRATIONS[-1]
_MINE = "00000000-0000-0000-0000-000000000001"
_THEIRS = "00000000-0000-0000-0000-000000000002"
_INSERT = """
    INSERT INTO public.tenant_computer_providers
        (tenant_id, computer_id, computer_name, reported_at)
    VALUES (%s, %s, 'My computer', now())
"""


def _apply(pg: EphemeralPostgres) -> None:
    for migration in _MIGRATIONS:
        done = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
        assert done.returncode == 0, done.stderr


def _member_of(pg: EphemeralPostgres, role: str) -> psycopg2.extensions.connection:
    conn = pg.connect(user="computers_test_member")
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"SET ROLE {role}")
    return conn


@pytest.fixture
def migrated(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    """Both roles, the migrations, and one row of each account in the table."""
    roles = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE ROLE tenant_projection_writer NOLOGIN; "
        "CREATE ROLE computers_test_member LOGIN NOSUPERUSER NOBYPASSRLS; "
        "CREATE ROLE app_dashboard NOLOGIN NOSUPERUSER NOBYPASSRLS; "
        "GRANT tenant_projection_writer, app_dashboard TO computers_test_member; "
        # Migration 097 gives the reader its schema right. Not left to PUBLIC.
        "REVOKE USAGE ON SCHEMA public FROM PUBLIC; "
        "GRANT USAGE ON SCHEMA public TO tenant_projection_writer, app_dashboard;",
    )
    assert roles.returncode == 0, roles.stderr
    _apply(ephemeral_postgres)
    owner = ephemeral_postgres.connect()
    with owner, owner.cursor() as cur:
        cur.execute(_INSERT, (_MINE, "a" * 32))
        cur.execute(_INSERT, (_THEIRS, "b" * 32))
    owner.close()
    return ephemeral_postgres


@pytest.fixture
def writer(
    migrated: EphemeralPostgres,
) -> Iterator[psycopg2.extensions.connection]:
    """The writer's role, not the owner."""
    conn = _member_of(migrated, "tenant_projection_writer")
    yield conn
    conn.close()


@pytest.fixture
def reader(
    migrated: EphemeralPostgres,
) -> Iterator[psycopg2.extensions.connection]:
    """The dashboard's role."""
    conn = _member_of(migrated, "app_dashboard")
    yield conn
    conn.close()


def _as(conn: psycopg2.extensions.connection, tenant: str) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT set_config('app.tenant_id', %s, false)", (tenant,))


def test_a_statement_without_the_account_touches_only_its_own_rows(
    writer: psycopg2.extensions.connection,
) -> None:
    for tenant in (_MINE, _THEIRS):
        _as(writer, tenant)
        with writer.cursor() as cur:
            cur.execute("SELECT tenant_id FROM public.tenant_computer_providers")
            assert cur.fetchall() == [(tenant,)]
            cur.execute(
                "UPDATE public.tenant_computer_providers SET computer_name = NULL"
            )
            assert cur.rowcount == 1


def test_a_row_for_another_account_is_refused(
    writer: psycopg2.extensions.connection,
) -> None:
    _as(writer, _MINE)
    with writer.cursor() as cur:
        cur.execute(_INSERT, (_MINE, "c" * 32))
        with pytest.raises(
            psycopg2.errors.InsufficientPrivilege, match="row-level security policy"
        ):
            cur.execute(_INSERT, (_THEIRS, "c" * 32))


def test_no_account_set_means_no_rows(
    writer: psycopg2.extensions.connection,
) -> None:
    with writer.cursor() as cur:
        cur.execute("SELECT count(*) FROM public.tenant_computer_providers")
        assert cur.fetchone() == (0,)


def test_the_writer_cannot_delete(writer: psycopg2.extensions.connection) -> None:
    _as(writer, _MINE)
    with writer.cursor() as cur, pytest.raises(psycopg2.errors.InsufficientPrivilege):
        cur.execute("DELETE FROM public.tenant_computer_providers")


def test_a_second_run_keeps_the_rows(
    writer: psycopg2.extensions.connection, ephemeral_postgres: EphemeralPostgres
) -> None:
    _apply(ephemeral_postgres)
    _as(writer, _MINE)
    with writer.cursor() as cur:
        cur.execute("SELECT computer_id FROM public.tenant_computer_providers")
        assert cur.fetchall() == [("a" * 32,)]


def test_the_reader_sees_only_the_rows_of_the_account_that_is_set(
    reader: psycopg2.extensions.connection,
) -> None:
    with reader.cursor() as cur:
        cur.execute("SELECT count(*) FROM public.tenant_computer_providers")
        assert cur.fetchone() == (0,)
    for tenant in (_MINE, _THEIRS):
        _as(reader, tenant)
        with reader.cursor() as cur:
            cur.execute("SELECT tenant_id FROM public.tenant_computer_providers")
            assert cur.fetchall() == [(tenant,)]


@pytest.mark.parametrize(
    "statement",
    [
        _INSERT,
        "UPDATE public.tenant_computer_providers SET computer_name = %s || %s",
        "DELETE FROM public.tenant_computer_providers "
        "WHERE tenant_id = %s AND computer_id <> %s",
    ],
    ids=["insert", "update", "delete"],
)
def test_the_reader_cannot_write(
    reader: psycopg2.extensions.connection, statement: str
) -> None:
    _as(reader, _MINE)
    with (
        reader.cursor() as cur,
        pytest.raises(
            psycopg2.errors.InsufficientPrivilege, match="permission denied for table"
        ),
    ):
        cur.execute(statement, (_MINE, "d" * 32))


def _rights_and_rows(pg: EphemeralPostgres) -> str:
    done = pg.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-c",
        "SELECT relacl FROM pg_class "
        "WHERE oid = 'public.tenant_computer_providers'::regclass; "
        "SELECT nspacl FROM pg_namespace WHERE nspname = 'public'; "
        "SELECT polname, polroles, pg_get_expr(polqual, polrelid) FROM pg_policy; "
        "SELECT * FROM public.tenant_computer_providers ORDER BY tenant_id;",
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_second_run_of_the_reader_grant_changes_nothing(
    migrated: EphemeralPostgres,
) -> None:
    before = _rights_and_rows(migrated)
    assert "app_dashboard=r/" in before, "control: the grant is in the listing"
    done = migrated.psql("-v", "ON_ERROR_STOP=1", "-f", str(_READ_GRANT))
    assert done.returncode == 0, done.stderr
    assert _rights_and_rows(migrated) == before


@pytest.mark.parametrize(
    "role",
    [None, "CREATE ROLE app_dashboard NOLOGIN BYPASSRLS"],
    ids=["no-role", "role-bypasses-the-policy"],
)
def test_the_reader_grant_stops_without_its_role(
    ephemeral_postgres: EphemeralPostgres, role: str | None
) -> None:
    if role is not None:
        made = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-c", role)
        assert made.returncode == 0, made.stderr
    done = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(_READ_GRANT))
    assert done.returncode != 0
    assert "app_dashboard role missing or RLS-bypassing" in done.stderr


# Every right on the server that names a role, one line each.
_ALL_RIGHTS = """
    SELECT kind, name, pg_get_userbyid(a.grantee), a.privilege_type
    FROM (
        SELECT 'relation' AS kind, oid::regclass::text AS name, relacl AS acl
          FROM pg_class
        UNION ALL
        SELECT 'column', attrelid::regclass::text || '.' || attname, attacl
          FROM pg_attribute
        UNION ALL SELECT 'schema', nspname, nspacl FROM pg_namespace
        UNION ALL SELECT 'database', datname, datacl FROM pg_database
        UNION ALL SELECT 'function', oid::regprocedure::text, proacl FROM pg_proc
        UNION ALL SELECT 'default', oid::text, defaclacl FROM pg_default_acl
    ) AS held, LATERAL aclexplode(held.acl) AS a
    UNION ALL
    SELECT 'member', pg_get_userbyid(roleid), pg_get_userbyid(member), 'MEMBER'
      FROM pg_auth_members
"""


def _all_rights(pg: EphemeralPostgres) -> set[tuple[str, ...]]:
    conn = pg.connect()
    with conn, conn.cursor() as cur:
        cur.execute(_ALL_RIGHTS)
        rows = set(cur.fetchall())
    conn.close()
    return rows


def test_the_reader_grant_alone_gives_select_on_the_one_table(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    made = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE ROLE app_dashboard NOLOGIN NOSUPERUSER NOBYPASSRLS; "
        "CREATE TABLE public.another_table (id int);",
        "-f",
        str(_MIGRATIONS[0]),
    )
    assert made.returncode == 0, made.stderr
    before = _all_rights(ephemeral_postgres)
    done = ephemeral_postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(_READ_GRANT))
    assert done.returncode == 0, done.stderr
    after = _all_rights(ephemeral_postgres)
    assert before - after == set()
    # The owner's own rights appear in the listing with the table's first grant.
    assert {row for row in after - before if row[2] != "postgres"} == {
        ("relation", "tenant_computer_providers", "app_dashboard", "SELECT")
    }

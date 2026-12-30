# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28737: one account's computers stay out of another account's reach, on a real Postgres.

Realistic failure modes:
1. The writer forgets the account in a statement, and one account's list is
   read, changed or emptied for another.
2. The writer runs with no account set and sees or writes every row.
3. A second run of the migrations drops rows or fails.
4. The writer can delete rows, which the plan does not give it.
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
)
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


@pytest.fixture
def writer(
    ephemeral_postgres: EphemeralPostgres,
) -> Iterator[psycopg2.extensions.connection]:
    """The writer's role, not the owner, with one row of each account in the table."""
    roles = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE ROLE tenant_projection_writer NOLOGIN; "
        "CREATE ROLE computers_test_member LOGIN NOSUPERUSER NOBYPASSRLS; "
        "GRANT tenant_projection_writer TO computers_test_member;",
    )
    assert roles.returncode == 0, roles.stderr
    _apply(ephemeral_postgres)
    owner = ephemeral_postgres.connect()
    with owner, owner.cursor() as cur:
        cur.execute(_INSERT, (_MINE, "a" * 32))
        cur.execute(_INSERT, (_THEIRS, "b" * 32))
    owner.close()
    conn = ephemeral_postgres.connect(user="computers_test_member")
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("SET ROLE tenant_projection_writer")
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

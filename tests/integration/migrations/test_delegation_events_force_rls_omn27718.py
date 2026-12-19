# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""FORCE ROW LEVEL SECURITY on delegation_events (OMN-27718).

On cloud dev delegation_events carried ENABLE but not FORCE row security, and its
owner is the dashboard login that is also the tenant-attribution reading
identity, so that login read across tenants. The only unconditional FORCE for
the table is node_projection_delegation 0023, which is fenced and superseded;
the operative 0037 re-asserts FORCE only when it was already on.

These tests apply the node_projection_delegation forward chain, as a lane that
released 0037 sees it (every id in the fence manifest skipped, except 0037), to
a scratch database, then apply the FORCE-enabling migration. Synthetic tenants
only.
"""

from __future__ import annotations

import re
from pathlib import Path

import psycopg2
import pytest
from psycopg2 import sql

from tests.integration.migrations.conftest import EphemeralPostgres

REPO_ROOT = Path(__file__).parent.parent.parent.parent
FORWARD = REPO_ROOT / "docker" / "migrations" / "forward"
NODES = FORWARD / "nodes"
DELEGATION = NODES / "node_projection_delegation"
FENCE_MANIFEST = FORWARD / "fenced-node-migrations.yaml"
FORCE_FILE = DELEGATION / "0072_force_rls_delegation_events.sql"
CONVERSION_0037 = (
    "node:node_projection_delegation:"
    "0037_delegation_events_uuid_mixed_representation_guard_before_set_role.sql"
)
FORCE_ID = "node:node_projection_delegation:0072_force_rls_delegation_events.sql"

TENANT_A = "11111111-1111-1111-1111-111111111111"
TENANT_B = "22222222-2222-2222-2222-222222222222"
EXTRA_ROLES = (
    "tenant_projection_writer",
    "omninode_runtime",
    "role_omnidash",
)
OWNER_ROLE = "scratch_dashboard_owner"
READER_ROLE = "scratch_tenant_reader"


def _fenced_ids() -> set[str]:
    return set(
        re.findall(r'^\s*-\s*id:\s*"([^"]+)"', FENCE_MANIFEST.read_text(), flags=re.M)
    )


def _chain_before_force() -> list[Path]:
    """The unfenced chain plus the released 0037, in apply order, before 0072."""
    fenced = _fenced_ids() - {CONVERSION_0037, FORCE_ID}
    files = [
        NODES
        / "node_projection_tenant_registry"
        / "0000_create_tenant_registry_mirror.sql"
    ]
    for path in sorted(DELEGATION.glob("*.sql"), key=lambda p: p.name):
        if path == FORCE_FILE:
            continue
        if f"node:node_projection_delegation:{path.name}" in fenced:
            continue
        files.append(path)
    return files


def _build_chain(server: EphemeralPostgres) -> None:
    setup = server.connect()
    try:
        setup.autocommit = True
        with setup.cursor() as cur:
            cur.execute("CREATE ROLE app_dashboard NOLOGIN NOBYPASSRLS")
            cur.execute("CREATE SCHEMA IF NOT EXISTS omninode_internal")
            for role in EXTRA_ROLES:
                cur.execute(f"CREATE ROLE {role} NOLOGIN NOBYPASSRLS")
            cur.execute(f"CREATE ROLE {OWNER_ROLE} LOGIN NOSUPERUSER NOBYPASSRLS")
            cur.execute(f"CREATE ROLE {READER_ROLE} LOGIN NOSUPERUSER NOBYPASSRLS")
    finally:
        setup.close()
    for migration in _chain_before_force():
        result = server.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
        assert result.returncode == 0, f"{migration.name}: {result.stderr}"
    # The cloud dev shape: a non-superuser dashboard login owns the table, row
    # security is enabled and not forced.
    setup = server.connect()
    try:
        setup.autocommit = True
        with setup.cursor() as cur:
            cur.execute(f"ALTER TABLE public.delegation_events OWNER TO {OWNER_ROLE}")
            cur.execute(
                "ALTER TABLE public.delegation_events ENABLE ROW LEVEL SECURITY"
            )
            cur.execute(
                "ALTER TABLE public.delegation_events NO FORCE ROW LEVEL SECURITY"
            )
            cur.execute(f"GRANT SELECT ON public.delegation_events TO {READER_ROLE}")
    finally:
        setup.close()


def _sample(data_type: str, tenant: str) -> object:
    if data_type in {"integer", "bigint", "smallint"}:
        return 1
    if data_type in {"numeric", "double precision", "real"}:
        return 1.0
    if data_type == "boolean":
        return False
    if data_type.startswith("timestamp"):
        return "2026-01-01T00:00:00Z"
    if data_type == "uuid":
        return tenant
    if data_type in {"jsonb", "json"}:
        return "{}"
    return f"omn27718-{tenant[:2]}"


def _seed(server: EphemeralPostgres) -> None:
    """One synthetic row per tenant, filling every required column generically."""
    conn = server.connect()
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'public' AND table_name = 'delegation_events' "
                "AND is_nullable = 'NO' AND column_default IS NULL "
                "AND column_name <> 'tenant_id' ORDER BY ordinal_position"
            )
            required = cur.fetchall()
            columns = ["tenant_id", *(name for name, _ in required)]
            for tenant in (TENANT_A, TENANT_B):
                values = [tenant, *(_sample(kind, tenant) for _, kind in required)]
                cur.execute(
                    sql.SQL(
                        "INSERT INTO public.delegation_events ({}) VALUES ({})"
                    ).format(
                        sql.SQL(", ").join(sql.Identifier(name) for name in columns),
                        sql.SQL(", ").join(sql.Placeholder() * len(columns)),
                    ),
                    values,
                )
    finally:
        conn.close()


def _flags(server: EphemeralPostgres) -> tuple[bool, bool]:
    conn = server.connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
                "WHERE oid = 'public.delegation_events'::regclass"
            )
            row = cur.fetchone()
            assert row is not None
            return (bool(row[0]), bool(row[1]))
    finally:
        conn.close()


def _visible_tenants(
    server: EphemeralPostgres, role: str, tenant: str | None
) -> set[str]:
    conn = server.connect()
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(f"SET ROLE {role}")
            if tenant is not None:
                cur.execute("SELECT set_config('app.tenant_id', %s, false)", (tenant,))
            try:
                cur.execute(
                    "SELECT DISTINCT tenant_id::text FROM public.delegation_events"
                )
            except psycopg2.Error:
                return set()
            return {row[0] for row in cur.fetchall()}
    finally:
        conn.close()


def _apply_force(server: EphemeralPostgres) -> None:
    applied = server.psql("-v", "ON_ERROR_STOP=1", "-f", str(FORCE_FILE))
    assert applied.returncode == 0, applied.stderr


@pytest.mark.integration
def test_chain_leaves_delegation_events_enabled_but_not_forced(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    """Control: the chain as released on cloud dev never forces the table."""
    _build_chain(ephemeral_postgres)
    assert _flags(ephemeral_postgres) == (True, False)


@pytest.mark.integration
def test_force_migration_sets_both_flags(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _build_chain(ephemeral_postgres)
    _apply_force(ephemeral_postgres)
    assert _flags(ephemeral_postgres) == (True, True)


@pytest.mark.integration
def test_owner_login_stops_reading_across_tenants(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _build_chain(ephemeral_postgres)
    _seed(ephemeral_postgres)
    before = _visible_tenants(ephemeral_postgres, OWNER_ROLE, None)
    assert before == {TENANT_A, TENANT_B}, "control: the owner reads both tenants"

    _apply_force(ephemeral_postgres)

    assert _visible_tenants(ephemeral_postgres, OWNER_ROLE, None) == set()
    assert _visible_tenants(ephemeral_postgres, OWNER_ROLE, TENANT_A) == {TENANT_A}


@pytest.mark.integration
def test_non_owner_tenant_login_cannot_read_another_tenant(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _build_chain(ephemeral_postgres)
    _seed(ephemeral_postgres)
    _apply_force(ephemeral_postgres)

    assert _visible_tenants(ephemeral_postgres, READER_ROLE, TENANT_A) == {TENANT_A}
    assert _visible_tenants(ephemeral_postgres, READER_ROLE, None) == set()


@pytest.mark.integration
def test_force_migration_is_idempotent(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    _build_chain(ephemeral_postgres)
    _apply_force(ephemeral_postgres)
    _apply_force(ephemeral_postgres)
    assert _flags(ephemeral_postgres) == (True, True)

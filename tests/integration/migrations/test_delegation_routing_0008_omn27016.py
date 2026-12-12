# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""delegation_routing_tenant_overlay 0008 restates 0004's end state; 0004 stays as recorded (OMN-27016).

Cloud dev's migrate job stopped at ``node_delegation_routing_reducer:0004``:
the ``provider`` column was already on the table but dev's ledger had no 0004
row, so every retry ran ``ADD COLUMN provider`` again. The record drifted, not
the migration, so 0004 keeps the bytes staging and prod recorded and 0008
brings any database to the same end state: one ``provider`` column and one
provider check constraint. These proofs run the real vendored files through
the production ``psql -v ON_ERROR_STOP=1 -f`` path on a real Postgres.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

_NODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_delegation_routing_reducer"
)
_0001 = _NODE_DIR / "0001_create_delegation_routing_tenant_overlay.sql"
_0002 = _NODE_DIR / "0002_overlay_positive_bound_constraints.sql"
_0003 = _NODE_DIR / "0003_grant_tenant_projection_writer_overlay_sequence.sql"
_0004 = _NODE_DIR / "0004_add_delegation_routing_tenant_overlay_provider.sql"
_0005 = _NODE_DIR / "0005_backfill_delegation_routing_tenant_overlay_provider.sql"
_0006 = _NODE_DIR / "0006_grant_app_dashboard_overlay.sql"
_0007 = _NODE_DIR / "0007_add_credential_ordered_models.sql"
_0008 = _NODE_DIR / "0008_delegation_routing_tenant_overlay_provider_rerunnable.sql"

#: The content_sha256 staging records for 0004 in node_schema_migrations.
_0004_RECORDED_SHA256 = (
    "a30c40cc429e37eff4d658852e9cb4af0cdbee1cbaf06f7a41380acfde116980"
)

_PROVIDER_TOKEN = "delegation_routing_tenant_overlay_provider_token"


def _apply(pg: EphemeralPostgres, path: Path) -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))
    assert result.returncode == 0, f"{path.name} failed:\n{result.stderr}"


def _scalar(pg: EphemeralPostgres, sql: str) -> str:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-At", "-c", sql)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _provider_shape(pg: EphemeralPostgres) -> tuple[str, str, str]:
    column = _scalar(
        pg,
        "SELECT count(*) FROM pg_attribute "
        "WHERE attrelid = 'public.delegation_routing_tenant_overlay'::regclass "
        "AND attname = 'provider' AND NOT attisdropped",
    )
    constraints = _scalar(
        pg,
        "SELECT count(*) FROM pg_constraint "
        "WHERE conrelid = 'public.delegation_routing_tenant_overlay'::regclass "
        "AND conname = 'delegation_routing_tenant_overlay_provider_token'",
    )
    definition = _scalar(
        pg,
        "SELECT coalesce(string_agg(pg_get_constraintdef(oid), ' | '), '') "
        "FROM pg_constraint "
        "WHERE conrelid = 'public.delegation_routing_tenant_overlay'::regclass "
        "AND conname = 'delegation_routing_tenant_overlay_provider_token'",
    )
    return column, constraints, definition


@pytest.fixture
def chain_db(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    for role in ("tenant_projection_writer", "app_dashboard"):
        created = ephemeral_postgres.psql(
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            f"CREATE ROLE {role} NOLOGIN NOSUPERUSER NOBYPASSRLS",
        )
        assert created.returncode == 0, created.stderr
    return ephemeral_postgres


def test_0004_keeps_the_bytes_staging_and_prod_recorded() -> None:
    """A changed 0004 stops every migrate that recorded it on the checksum."""
    digest = hashlib.sha256(_0004.read_bytes()).hexdigest()
    assert digest == _0004_RECORDED_SHA256


@pytest.mark.integration
def test_0008_completes_a_drifted_table_after_0005_to_0007(
    chain_db: EphemeralPostgres,
) -> None:
    """Cloud dev: column added outside the ledger, then 0005 to 0008 run."""
    for path in (_0001, _0002, _0003):
        _apply(chain_db, path)
    _scalar(
        chain_db,
        "ALTER TABLE delegation_routing_tenant_overlay ADD COLUMN provider TEXT",
    )

    for path in (_0005, _0006, _0007, _0008):
        _apply(chain_db, path)

    column, constraints, definition = _provider_shape(chain_db)
    assert column == "1"
    assert constraints == "1"
    assert "^[a-z][a-z0-9_-]{0,63}$" in definition


@pytest.mark.integration
def test_full_chain_then_0008_again_keeps_one_column_and_constraint(
    chain_db: EphemeralPostgres,
) -> None:
    """Prod and a fresh database: 0001 to 0008 clean, then 0008 a second time."""
    for path in (_0001, _0002, _0003, _0004, _0005, _0006, _0007, _0008):
        _apply(chain_db, path)
    fresh = _provider_shape(chain_db)

    _apply(chain_db, _0008)

    assert _provider_shape(chain_db) == fresh
    assert fresh[0] == "1"
    assert fresh[1] == "1"


@pytest.mark.integration
def test_0008_keeps_rejecting_a_bad_provider_token(
    chain_db: EphemeralPostgres,
) -> None:
    for path in (_0001, _0002, _0003, _0004, _0005, _0006, _0007, _0008, _0008):
        _apply(chain_db, path)
    rejected = chain_db.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "INSERT INTO delegation_routing_tenant_overlay "
        "(tenant_id, task_type, backend_id, endpoint_url, model_name, provider) "
        "VALUES ('t', 'k', 'b', 'http://x', 'm', 'Bad Provider')",
    )
    assert rejected.returncode != 0
    assert _PROVIDER_TOKEN in rejected.stderr

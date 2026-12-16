# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""capability_scores policy stays type-correct after 0003 (OMN-27064, OMN-27145).

0002 is applied on dev and is never edited; the forward migration 0006 carries
the type-aware policy and is the "rerun" after 0003.

0003 converts ``capability_scores.tenant_id`` TEXT -> UUID.  A migrate that
applies 0002 again afterwards used to fail at its ``CREATE POLICY`` with
``operator does not exist: uuid = text``, because 0002 compares the column to
``current_setting('app.tenant_id', true)`` (TEXT) with no cast.  These proofs run
the real vendored files through the production ``psql -v ON_ERROR_STOP=1 -f``
path on a real Postgres, on both column shapes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

_NODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_canary_score_reducer"
)
_0001 = _NODE_DIR / "0001_create_capability_scores.sql"
_0002 = _NODE_DIR / "0002_capability_scores_tenant_id_and_rls.sql"
_0003 = _NODE_DIR / "0003_capability_scores_tenant_id_to_uuid.sql"
_0006 = _NODE_DIR / "0006_capability_scores_policy_type_aware_forward.sql"


def _apply(pg: EphemeralPostgres, path: Path) -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))
    assert result.returncode == 0, f"{path.name} failed:\n{result.stderr}"


def _scalar(pg: EphemeralPostgres, sql: str) -> str:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-At", "-c", sql)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture
def chain_db(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    role = ephemeral_postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE ROLE app_dashboard NOLOGIN NOSUPERUSER NOBYPASSRLS",
    )
    assert role.returncode == 0, role.stderr
    return ephemeral_postgres


@pytest.mark.integration
def test_0002_reruns_cleanly_after_0003_on_a_uuid_column(
    chain_db: EphemeralPostgres,
) -> None:
    for path in (_0001, _0002, _0003):
        _apply(chain_db, path)
    assert (
        _scalar(
            chain_db,
            "SELECT atttypid::regtype::text FROM pg_attribute "
            "WHERE attrelid = 'public.capability_scores'::regclass "
            "AND attname = 'tenant_id'",
        )
        == "uuid"
    )

    _apply(chain_db, _0006)

    assert (
        _scalar(
            chain_db,
            "SELECT atttypid::regtype::text FROM pg_attribute "
            "WHERE attrelid = 'public.capability_scores'::regclass "
            "AND attname = 'tenant_id'",
        )
        == "uuid"
    )
    assert (
        _scalar(
            chain_db,
            "SELECT count(*) FROM pg_policies WHERE tablename = 'capability_scores' "
            "AND policyname = 'tenant_isolation'",
        )
        == "1"
    )


@pytest.mark.integration
def test_rerun_policy_still_isolates_rows_by_uuid_tenant(
    chain_db: EphemeralPostgres,
) -> None:
    for path in (_0001, _0002, _0003, _0006):
        _apply(chain_db, path)
    isolated = chain_db.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-c",
        "SET ROLE app_dashboard; "
        "SET app.tenant_id = '820272f9-4aaf-5add-a2df-0af942852ab2'; "
        "SELECT count(*) FROM public.capability_scores;",
    )
    assert isolated.returncode == 0, isolated.stderr
    assert isolated.stdout.strip().splitlines()[-1] == "0"
    unset = chain_db.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-At",
        "-c",
        "SET ROLE app_dashboard; RESET app.tenant_id; "
        "SELECT count(*) FROM public.capability_scores;",
    )
    assert unset.returncode != 0 or unset.stdout.strip().splitlines()[-1] == "0"


@pytest.mark.integration
def test_0002_twice_on_a_text_column_keeps_the_text_policy(
    chain_db: EphemeralPostgres,
) -> None:
    for path in (_0001, _0002, _0002):
        _apply(chain_db, path)
    assert (
        _scalar(
            chain_db,
            "SELECT atttypid::regtype::text FROM pg_attribute "
            "WHERE attrelid = 'public.capability_scores'::regclass "
            "AND attname = 'tenant_id'",
        )
        == "text"
    )
    assert "::uuid" not in _scalar(
        chain_db,
        "SELECT qual FROM pg_policies WHERE tablename = 'capability_scores'",
    )

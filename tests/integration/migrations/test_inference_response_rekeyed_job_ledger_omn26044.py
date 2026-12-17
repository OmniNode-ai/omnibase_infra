# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""node_projection_delegation_inference_response 0001 replays over a re-keyed table (OMN-26044).

Once past node_projection_delegation 0037, the staging migration Job stopped at
this directory's 0001: ``check constraint ..._singleton_key_check ... is violated
by some row``. The table was already re-keyed per tenant by 0002 (one empty row
keyed 'omninode') while ``public.node_schema_migrations`` recorded neither 0001
nor 0002. 0000z repairs exactly that state but reads only
``platform_catalog.schema_migrations``, which the Job never writes; 0000zz reads
the Job's ledger. These proofs replay the Job's loop over the directory on a
real Postgres.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

_FORWARD = Path(__file__).resolve().parents[3] / "docker" / "migrations" / "forward"
_NODE = "node_projection_delegation_inference_response"
_DIR = _FORWARD / "nodes" / _NODE
_0000Z = _DIR / "0000z_keep_tenant_rekeyed_shape_before_0001.sql"
_0000ZZ = _DIR / "0000zz_keep_tenant_rekeyed_shape_reading_the_job_ledger.sql"
_0001 = _DIR / "0001_create_projection_delegation_inference_response_text.sql"
_0002 = _DIR / "0002_inference_response_text_tenant_rekey.sql"
_FENCED = set(
    re.findall(
        r'^\s*-\s*id:\s*"([^"]*)"',
        (_FORWARD / "fenced-node-migrations.yaml").read_text(),
        re.MULTILINE,
    )
)
_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS node_schema_migrations (
  version     TEXT PRIMARY KEY,
  applied_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  checksum    TEXT NOT NULL DEFAULT ''
);
"""


def _version(path: Path) -> str:
    return f"node:{_NODE}:{path.name}"


def _files(*, without: tuple[Path, ...] = ()) -> list[Path]:
    return [
        path
        for path in sorted(_DIR.glob("*.sql"))
        if path not in without and _version(path) not in _FENCED
    ]


def _rows(
    pg: EphemeralPostgres, statement: str, params: tuple[str, ...] = ()
) -> list[str]:
    conn = pg.connect()
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(statement, params)
            if cur.description is None:
                return []
            return [str(row[0]) for row in cur.fetchall()]
    finally:
        conn.close()


def _apply(pg: EphemeralPostgres, path: Path) -> None:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-f", str(path))
    assert result.returncode == 0, f"{path.name} failed:\n{result.stderr}"


def _record(pg: EphemeralPostgres, path: Path) -> None:
    _rows(
        pg,
        "INSERT INTO node_schema_migrations (version) VALUES (%s) ON CONFLICT DO NOTHING",
        (_version(path),),
    )


def _job(pg: EphemeralPostgres, *, without: tuple[Path, ...] = ()) -> None:
    applied = set(_rows(pg, "SELECT version FROM node_schema_migrations"))
    for path in _files(without=without):
        if _version(path) in applied:
            continue
        _apply(pg, path)
        _record(pg, path)


def _keys(pg: EphemeralPostgres) -> list[str]:
    return _rows(
        pg,
        "SELECT singleton_key FROM public.projection_delegation_inference_response_text "
        "ORDER BY 1",
    )


@pytest.fixture
def staging(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    """Staging on 2026-12-17: the table re-keyed by 0002, 0000z recorded and
    neither 0001 nor 0002 in node_schema_migrations."""
    pg = ephemeral_postgres
    _rows(pg, "CREATE ROLE tenant_projection_writer NOLOGIN")
    _apply(pg, _0001)
    _apply(pg, _0002)
    _rows(pg, _LEDGER_DDL)
    _apply(pg, _0000Z)
    _record(pg, _0000Z)
    assert _keys(pg) == ["omninode"]
    return pg


@pytest.mark.integration
def test_without_0000zz_the_staging_state_stops_at_0001(
    staging: EphemeralPostgres,
) -> None:
    """Red first: the staging Job's own failure, reproduced."""
    with pytest.raises(AssertionError) as failure:
        _job(staging, without=(_0000ZZ,))

    assert _0001.name in str(failure.value)
    assert "singleton_key_check" in str(failure.value)


@pytest.mark.integration
def test_the_staging_state_applies_the_directory(staging: EphemeralPostgres) -> None:
    _job(staging)

    assert _keys(staging) == ["omninode"]
    recorded = set(_rows(staging, "SELECT version FROM node_schema_migrations"))
    assert {_version(path) for path in _files()} <= recorded


@pytest.mark.integration
def test_a_row_holding_data_is_refused_and_kept(staging: EphemeralPostgres) -> None:
    _rows(
        staging,
        "UPDATE public.projection_delegation_inference_response_text "
        "SET latest_generated_text = 'kept'",
    )

    result = staging.psql("-v", "ON_ERROR_STOP=1", "-f", str(_0000ZZ))

    assert result.returncode != 0
    assert "holds data" in result.stderr
    assert _keys(staging) == ["omninode"]


@pytest.mark.integration
def test_recorded_0001_changes_nothing(staging: EphemeralPostgres) -> None:
    _record(staging, _0001)

    _apply(staging, _0000ZZ)

    assert _keys(staging) == ["omninode"]


@pytest.mark.integration
def test_fresh_database_applies_the_directory(
    ephemeral_postgres: EphemeralPostgres,
) -> None:
    pg = ephemeral_postgres
    _rows(pg, "CREATE ROLE tenant_projection_writer NOLOGIN")
    _rows(pg, _LEDGER_DDL)

    _job(pg)

    assert _keys(pg) == ["omninode"]

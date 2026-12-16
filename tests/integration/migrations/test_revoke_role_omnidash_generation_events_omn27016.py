# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Proof for OMN-27016: migration 0071 removes role_omnidash write access to
public.generation_events while keeping SELECT, and the post-condition assertion
in the migration itself fails closed when the executing role cannot actually
revoke the grant.

The lane fixture replays the real migration chain (0008 -> 0027 -> 0035) as a
non-superuser migrator so the starting state matches the live dev read of
2026-12-12T14:59Z, then exercises 0071 against it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = pytest.mark.integration

_NODE_DIR = (
    Path(__file__).resolve().parents[3]
    / "docker"
    / "migrations"
    / "forward"
    / "nodes"
    / "node_projection_delegation"
)
_0008 = _NODE_DIR / "0008_generation_events.sql"
_0027 = _NODE_DIR / "0027_generation_events_tenant_rls.sql"
_0035 = _NODE_DIR / "0035_grant_omninode_runtime_generation_events.sql"
_0071 = _NODE_DIR / "0071_revoke_role_omnidash_generation_events_write.sql"

MIGRATOR = "omn27016_migrator"


def _psql_as(
    pg: EphemeralPostgres, role: str, path: Path
) -> subprocess.CompletedProcess[str]:
    """Run a migration file as a non-superuser role, in one psql session.

    ``SET ROLE`` drops the superuser's rights for the rest of the session, so a
    REVOKE in the file is checked against ``role``'s own grants, as on a lane.
    """
    return pg.psql("-v", "ON_ERROR_STOP=1", "-c", f"SET ROLE {role}", "-f", str(path))


def _scalar(pg: EphemeralPostgres, sql: str) -> str:
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-At", "-c", sql)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _ok(pg: EphemeralPostgres, sql: str) -> None:
    """Run setup SQL as the superuser; a failed setup must not pass silently."""
    result = pg.psql("-v", "ON_ERROR_STOP=1", "-c", sql)
    assert result.returncode == 0, result.stderr


def _can(pg: EphemeralPostgres, role: str, priv: str) -> bool:
    return (
        _scalar(
            pg,
            f"SELECT has_table_privilege('{role}', 'public.generation_events', '{priv}')",
        )
        == "t"
    )


@pytest.fixture
def lane(ephemeral_postgres: EphemeralPostgres) -> EphemeralPostgres:
    pg = ephemeral_postgres

    _ok(
        pg,
        f"CREATE ROLE {MIGRATOR} NOLOGIN NOSUPERUSER NOBYPASSRLS;"
        "CREATE ROLE role_omnidash NOLOGIN NOSUPERUSER NOBYPASSRLS;"
        "CREATE ROLE app_dashboard NOLOGIN NOSUPERUSER NOBYPASSRLS;"
        "CREATE ROLE omninode_runtime NOLOGIN NOSUPERUSER NOBYPASSRLS;"
        f"GRANT CREATE, USAGE ON SCHEMA public TO {MIGRATOR};"
        # Extensions come from the admin login on the lanes (the dev users job's
        # EXTENSION_DATABASES), never from the migrate login, so here too.
        "CREATE EXTENSION IF NOT EXISTS pgcrypto;",
    )

    for path in (_0008, _0027, _0035):
        result = _psql_as(pg, MIGRATOR, path)
        assert result.returncode == 0, f"{path.name} failed: {result.stderr}"

    return pg


def test_starting_state_matches_dev(lane: EphemeralPostgres) -> None:
    """Before 0071, role_omnidash can INSERT, UPDATE and SELECT (the defect)."""
    assert _can(lane, "role_omnidash", "INSERT") is True
    assert _can(lane, "role_omnidash", "UPDATE") is True
    assert _can(lane, "role_omnidash", "SELECT") is True


def test_0071_removes_the_write_and_keeps_read(lane: EphemeralPostgres) -> None:
    result = _psql_as(lane, MIGRATOR, _0071)
    assert result.returncode == 0, result.stderr

    assert _can(lane, "role_omnidash", "INSERT") is False
    assert _can(lane, "role_omnidash", "UPDATE") is False
    assert _can(lane, "role_omnidash", "SELECT") is True

    assert _can(lane, "omninode_runtime", "INSERT") is True
    assert _can(lane, "omninode_runtime", "UPDATE") is True

    assert _can(lane, "app_dashboard", "SELECT") is True
    assert _can(lane, "app_dashboard", "INSERT") is False


def test_0071_removes_every_write_a_local_lane_also_grants(
    lane: EphemeralPostgres,
) -> None:
    """A local or self-hosted lane also gives role_omnidash DELETE.

    Flat migration 096 grants it SELECT, INSERT, UPDATE and DELETE on every
    table in schema public (and as a default privilege), so after a from-empty
    build it holds DELETE on generation_events too. Measured on a fresh compose
    build on 2026-12-12. Jonah's ruling is no write access, so every write goes.
    """
    _ok(
        lane,
        "SET ROLE omn27016_migrator;"
        "GRANT DELETE, TRUNCATE ON public.generation_events TO role_omnidash;",
    )
    assert _can(lane, "role_omnidash", "DELETE") is True

    result = _psql_as(lane, MIGRATOR, _0071)
    assert result.returncode == 0, result.stderr

    for privilege in ("INSERT", "UPDATE", "DELETE", "TRUNCATE"):
        assert _can(lane, "role_omnidash", privilege) is False, privilege
    assert _can(lane, "role_omnidash", "SELECT") is True
    assert _can(lane, "omninode_runtime", "INSERT") is True


def test_0071_is_idempotent(lane: EphemeralPostgres) -> None:
    first = _psql_as(lane, MIGRATOR, _0071)
    assert first.returncode == 0, first.stderr

    second = _psql_as(lane, MIGRATOR, _0071)
    assert second.returncode == 0, second.stderr

    assert _can(lane, "role_omnidash", "INSERT") is False


def _hand_table_to_another_owner(lane: EphemeralPostgres) -> None:
    """Make role_omnidash's write a grant the migrator neither gave nor owns.

    ALTER TABLE ... OWNER rewrites the grantor of the existing grants to the new
    owner, which is the August cloud dev shape (table owned and grant given by an
    admin login, migrations run by another).
    """
    _ok(
        lane,
        "CREATE ROLE omn27016_other_owner NOLOGIN NOSUPERUSER NOBYPASSRLS;"
        "ALTER TABLE public.generation_events OWNER TO omn27016_other_owner;",
    )


def test_0071_fails_closed_when_the_runner_is_not_the_grantor(
    lane: EphemeralPostgres,
) -> None:
    """The runner can read the table but did not give the grant.

    Postgres only warns and removes nothing, so the post-condition is what
    stops the file.
    """
    _hand_table_to_another_owner(lane)
    _ok(lane, f"GRANT SELECT ON public.generation_events TO {MIGRATOR};")

    result = _psql_as(lane, MIGRATOR, _0071)
    assert result.returncode != 0
    assert "division by zero" in result.stderr
    assert _can(lane, "role_omnidash", "INSERT") is True


def test_0071_fails_closed_when_the_runner_holds_nothing(
    lane: EphemeralPostgres,
) -> None:
    """The runner holds no privilege on the table: Postgres refuses the REVOKE."""
    _hand_table_to_another_owner(lane)

    result = _psql_as(lane, MIGRATOR, _0071)
    assert result.returncode != 0
    assert "permission denied" in result.stderr
    assert _can(lane, "role_omnidash", "INSERT") is True


def test_0071_without_role_omnidash_warns_and_passes(lane: EphemeralPostgres) -> None:
    """When role_omnidash does not exist the migration warns and passes."""
    _ok(
        lane,
        "REVOKE ALL ON public.generation_events FROM role_omnidash;"
        "REVOKE ALL ON SCHEMA public FROM role_omnidash;"
        "DROP ROLE role_omnidash;",
    )

    result = _psql_as(lane, MIGRATOR, _0071)
    assert result.returncode == 0, result.stderr
    assert "role_omnidash role missing" in result.stderr

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The required_contexts sequence has its owner at the committed pin (OMN-28369).

The vendored node migrations are applied to a throwaway PostgreSQL through psql,
the sequence name is read from the catalog, and the production SQL gate
(``validate_changed_sql``) judges a grant on it against the omnimarket ownership
manifest at the committed contract pin. A sequence that manifest does not
declare is refused.

The manifest is read from ``.proof-dependencies/omnimarket-pin``, and that
checkout must sit at the committed pin, so no other omnimarket tree can supply
the owner.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)
from scripts.ci.check_application_database_sql import validate_changed_sql
from scripts.resolve_omnimarket_contract_pin import resolve_pin
from tests.integration.migrations.conftest import EphemeralPostgres, _unavailable

pytestmark = [pytest.mark.integration, pytest.mark.ephemeral_pg]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PIN_ROOT = _REPO_ROOT / ".proof-dependencies" / "omnimarket-pin"
_PIN_MANIFEST = _PIN_ROOT / "scripts" / "application-relation-ownership.yaml"
_MIGRATIONS = (
    _REPO_ROOT / "docker/migrations/forward/nodes/node_projection_required_contexts"
)


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env=scrub_git_location_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit(repository: Path, message: str) -> str:
    _git(repository, "add", ".")
    _git(
        repository,
        "-c",
        "user.name=OMN-28369 proof",
        "-c",
        "user.email=omn-28369@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        message,
    )
    return _git(repository, "rev-parse", "HEAD")


def _pinned_manifest() -> Path:
    if not _PIN_MANIFEST.is_file():
        _unavailable(f"no omnimarket checkout at the committed pin: {_PIN_ROOT}")
    assert _git(_PIN_ROOT, "rev-parse", "HEAD") == resolve_pin()
    return _PIN_MANIFEST


def _sequence_after_migrations(postgres: EphemeralPostgres) -> str:
    """Apply the vendored migrations and return the table's one sequence."""
    prerequisites = postgres.psql(
        "-v",
        "ON_ERROR_STOP=1",
        "-c",
        "CREATE ROLE omninode_runtime; CREATE SCHEMA omninode_internal;",
    )
    assert prerequisites.returncode == 0, prerequisites.stderr
    migrations = sorted(_MIGRATIONS.glob("*.sql"))
    assert migrations, _MIGRATIONS
    for migration in migrations:
        applied = postgres.psql("-v", "ON_ERROR_STOP=1", "-f", str(migration))
        assert applied.returncode == 0, applied.stderr

    connection = postgres.connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT n.nspname || '.' || s.relname
                FROM pg_depend d
                JOIN pg_class s ON s.oid = d.objid AND s.relkind = 'S'
                JOIN pg_namespace n ON n.oid = s.relnamespace
                WHERE d.refobjid = 'omninode_internal.required_contexts'::regclass
                  AND d.deptype = 'a'
                """
            )
            sequences = [str(row[0]) for row in cursor.fetchall()]
    finally:
        connection.close()
    assert len(sequences) == 1, sequences
    return sequences[0]


def grant_violations(tmp_path: Path, sequence: str, manifest: Path) -> tuple[str, ...]:
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--initial-branch=main")
    base = _commit(repository, "baseline")
    (repository / "grant.sql").write_text(
        f"GRANT USAGE ON SEQUENCE {sequence} TO omninode_runtime;\n",
        encoding="utf-8",
    )
    head = _commit(repository, "grant on a sequence")
    return validate_changed_sql(
        repository, base, head, ownership_manifest_paths=(manifest,)
    ).violations


def test_the_migrated_sequence_has_its_owner_at_the_pin(
    ephemeral_postgres: EphemeralPostgres, tmp_path: Path
) -> None:
    manifest = _pinned_manifest()
    sequence = _sequence_after_migrations(ephemeral_postgres)

    assert sequence == "omninode_internal.required_contexts_projection_cursor_seq"
    assert grant_violations(tmp_path, sequence, manifest) == ()


def test_a_sequence_without_a_pinned_owner_is_refused(
    ephemeral_postgres: EphemeralPostgres, tmp_path: Path
) -> None:
    manifest = _pinned_manifest()
    unpinned = f"{_sequence_after_migrations(ephemeral_postgres)}_unpinned"

    assert grant_violations(tmp_path, unpinned, manifest) == (
        f"grant.sql: application target {unpinned} requires exactly one "
        "ownership declaration",
    )

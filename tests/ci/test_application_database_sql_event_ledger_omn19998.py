# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The changed-SQL gate accepts a new key on the service-database event ledger."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from scripts.ci.check_application_database_sql import validate_changed_sql

pytestmark = pytest.mark.unit

_SQL = (
    "CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS uk_event_ledger_kafka_record\n"
    "    ON public.event_ledger (topic, partition, kafka_offset);\n"
)
_EXEMPT = "docker/migrations/forward/119_key_ledger_idempotency_on_record.sql"


def _violations(repository: Path, migration: str) -> tuple[str, ...]:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@invalid", *args],
            cwd=repository,
            check=True,
            capture_output=True,
            env=scrub_git_location_env(os.environ),
        )

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "base")
    path = repository / migration
    path.parent.mkdir(parents=True)
    path.write_text(_SQL, encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "head")
    return validate_changed_sql(
        repository, "HEAD~1", "HEAD", ownership_manifest_paths=()
    ).violations


def test_the_exact_migration_path_is_accepted(tmp_path: Path) -> None:
    assert _violations(tmp_path, _EXEMPT) == ()


def test_the_same_statement_elsewhere_is_refused(tmp_path: Path) -> None:
    violations = _violations(tmp_path, "docker/migrations/forward/120_other.sql")
    assert any("public.event_ledger" in violation for violation in violations)

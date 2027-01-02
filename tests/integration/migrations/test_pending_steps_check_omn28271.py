# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The read-only pending-steps check of the forward-migration runner (OMN-28271 AC6).

A lab update applied by hand left the database step out while the new image held code
that needed it, and the database refused the writes. ``--check-pending`` compares the
bundle with a database's ledgers before a new image takes a member: it applies
nothing, prints every bundle step the database has not applied and exits non-zero
unless each is named with ``--left-out``.

Both ledger layouts the lab holds are covered: the compose runner's
(``public.schema_migrations.migration_id`` and ``platform_catalog``) and the cluster
Job's (``public.schema_migrations.version`` and ``public.node_schema_migrations``).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.integration.migrations.test_application_migration_ledger_omn15413 import (
    RUNNER,
    Pg16Cluster,
    pg16,
)

__all__ = ["pg16"]

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.serial]

FLAT = ("docker/001_first.sql", "docker/002_second.sql")
NODE = ("node:node_alpha:0001_first.sql", "node:node_alpha:0002_second.sql")

_COMPOSE_LEDGER = """
CREATE TABLE public.schema_migrations (migration_id TEXT PRIMARY KEY);
CREATE SCHEMA platform_catalog;
CREATE TABLE platform_catalog.schema_migrations (version TEXT, checksum_kind TEXT);
"""
_JOB_LEDGER = """
CREATE TABLE public.schema_migrations (version TEXT PRIMARY KEY);
CREATE TABLE public.node_schema_migrations (version TEXT PRIMARY KEY);
"""


def _bundle(tmp_path: Path) -> Path:
    """A bundle of two flat and two node steps; running one would create a table."""
    forward = tmp_path / "forward"
    node_dir = forward / "nodes" / "node_alpha"
    node_dir.mkdir(parents=True)
    for index, step in enumerate((*FLAT, *NODE)):
        parent = forward if step.startswith("docker/") else node_dir
        name = step.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        (parent / name).write_text(f"CREATE TABLE public.ran_{index} (id INT);\n")
    for manifest in (
        "fenced-node-migrations.yaml",
        "grandfathered-force-rls-migrations.yaml",
    ):
        (forward / manifest).write_text("migrations:\n")
    return forward


def _database(pg16: Pg16Cluster, name: str, ledger: str) -> str:
    pg16.create_database(name)
    pg16.command(name, input_text=ledger)
    return name


def _record(pg16: Pg16Cluster, database: str, steps: tuple[str, ...]) -> None:
    compose = pg16.sql(
        database, "SELECT to_regclass('platform_catalog.schema_migrations')"
    )
    for step in steps:
        value = step
        if step.startswith("docker/"):
            value = step if compose else step.removeprefix("docker/")
            statement = "INSERT INTO public.schema_migrations VALUES (:'step');"
        elif compose:
            statement = (
                "INSERT INTO platform_catalog.schema_migrations "
                "VALUES (:'step', 'content_sha256');"
            )
        else:
            statement = "INSERT INTO public.node_schema_migrations VALUES (:'step');"
        pg16.command(database, "-v", f"step={value}", input_text=statement)


def _check(
    pg16: Pg16Cluster, bundle: Path, database: str, *arguments: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["sh", str(RUNNER), "--check-pending", *arguments],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env={
            **os.environ,
            "PATH": f"{pg16.bin_dir}{os.pathsep}{os.environ['PATH']}",
            "POSTGRES_HOST": "127.0.0.1",
            "POSTGRES_PORT": str(pg16.port),
            "POSTGRES_USER": "postgres",
            "POSTGRES_PASSWORD": "",
            "POSTGRES_DB": database,
            "NODE_POSTGRES_DB": database,
            "MIGRATIONS_DIR": str(bundle),
            "ONEX_MIGRATION_LANE": "",
            "ONEX_DB_SLOT": "",
        },
    )


def _named(steps: tuple[str, ...]) -> list[str]:
    return [argument for step in steps for argument in ("--left-out", step)]


@pytest.mark.parametrize(
    ("layout", "ledger"),
    [("compose", _COMPOSE_LEDGER), ("job", _JOB_LEDGER)],
    ids=["compose", "job"],
)
def test_each_missing_step_is_refused_by_name_and_nothing_is_applied(
    pg16: Pg16Cluster, tmp_path: Path, layout: str, ledger: str
) -> None:
    database = _database(pg16, f"omn28271_missing_{layout}", ledger)
    _record(pg16, database, (FLAT[0], NODE[0]))

    result = _check(pg16, _bundle(tmp_path), database)

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"MISSING {database} {FLAT[1]}" in result.stdout
    assert f"MISSING {database} {NODE[1]}" in result.stdout
    assert FLAT[0] not in result.stdout
    assert NODE[0] not in result.stdout
    assert (
        pg16.sql(
            database, "SELECT count(*) FROM pg_tables WHERE tablename LIKE 'ran_%'"
        )
        == "0"
    )
    assert pg16.sql(database, "SELECT count(*) FROM public.schema_migrations") == "1"


def test_it_passes_only_when_every_missing_step_is_named(
    pg16: Pg16Cluster, tmp_path: Path
) -> None:
    database = _database(pg16, "omn28271_named", _COMPOSE_LEDGER)
    _record(pg16, database, (FLAT[0], NODE[0]))
    bundle = _bundle(tmp_path)

    one_named = _check(pg16, bundle, database, *_named((FLAT[1],)))
    all_named = _check(pg16, bundle, database, *_named((FLAT[1], NODE[1])))

    assert one_named.returncode == 1, one_named.stdout + one_named.stderr
    assert f"MISSING {database} {NODE[1]}" in one_named.stdout
    assert all_named.returncode == 0, all_named.stdout + all_named.stderr
    assert f"LEFT-OUT {database} {NODE[1]}" in all_named.stdout


def test_a_database_with_no_ledger_is_missing_every_step(
    pg16: Pg16Cluster, tmp_path: Path
) -> None:
    database = _database(pg16, "omn28271_empty", "SELECT 1;")

    result = _check(pg16, _bundle(tmp_path), database)

    assert result.returncode == 1, result.stdout + result.stderr
    for step in (*FLAT, *NODE):
        assert f"MISSING {database} {step}" in result.stdout


def test_a_database_that_cannot_be_read_is_not_a_pass(
    pg16: Pg16Cluster, tmp_path: Path
) -> None:
    result = _check(pg16, _bundle(tmp_path), "omn28271_no_such_database")

    assert result.returncode == 2, result.stdout + result.stderr
    assert "CANNOT CHECK" in result.stderr


@pytest.mark.parametrize("arguments", [["--check-pendng"], ["--left-out", "x"]])
def test_an_unknown_argument_never_falls_through_to_applying(
    arguments: list[str], tmp_path: Path
) -> None:
    result = subprocess.run(
        ["sh", str(RUNNER), *arguments],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={"PATH": os.environ["PATH"], "MIGRATIONS_DIR": str(tmp_path)},
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "usage:" in result.stderr

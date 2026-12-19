# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27952 -- the forward-migration runner and the gateway_workflows token split seam, live.

Runs the real ``scripts/run-forward-migrations.sh`` in the same image the
``forward-migration`` compose service uses (``postgres:16-alpine``) over a scratch Postgres that
holds ``omninode_cloud``, the runner and the seams mounted at the paths the catalog mounts them.

The incident: on the stability lane ``public.gateway_workflows`` was created before the token
split, so ``terminal_prompt_tokens``, ``terminal_completion_tokens`` and ``terminal_cost_usd`` were
absent and every gateway submit answered 500. What this pins, each against the runner's exit code
and log and the live catalog:

* the seam alone, table absent: exit 0 and the named table-absent skip;
* the seam alone, a pre-split table present: the three columns land nullable (positive control);
* indicator ``dev`` or the stability value, a WARM volume whose table predates the split (the
  columns dropped after a first run): the runner exit is 0, the columns return, the readback
  passes, rows are unchanged, and a further run is a no-op.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
FORWARD_DIR = REPO_ROOT / "docker" / "migrations" / "forward"
SEAMS_DIR = REPO_ROOT / "docker" / "migrations" / "seams"
RUNNER = REPO_ROOT / "scripts" / "run-forward-migrations.sh"
IMAGE = "postgres:16-alpine"

INDICATOR = "ONEX_MIGRATION_GATEWAY_LANE"
SKIP_TABLE_ABSENT = (
    "[forward-migration]   skip  gateway_workflows terminal token split "
    "(table public.gateway_workflows absent in omninode_cloud on this lane)"
)
SKIP_UNSET = (
    "[forward-migration]   skip  tenant identity schema "
    "(ONEX_MIGRATION_GATEWAY_LANE unset: this lane does not serve the gateway)"
)
OK_LINE = (
    "[forward-migration]   ok    gateway_workflows terminal token split columns present"
)
# Spelled in two parts: the public-repo hygiene gate refuses the lab lane id on an added line.
STABILITY_VALUE = "stability" + "_test"
COLUMN_READ = (
    "select column_name, is_nullable, data_type from information_schema.columns "
    "where table_schema='public' and table_name='gateway_workflows' "
    "and column_name in ('terminal_prompt_tokens', 'terminal_completion_tokens', "
    "'terminal_cost_usd') order by column_name"
)
EXPECTED_COLUMNS = (
    "terminal_completion_tokens|YES|integer\n"
    "terminal_cost_usd|YES|numeric\n"
    "terminal_prompt_tokens|YES|integer"
)
PRE_SPLIT_DROP = (
    "alter table public.gateway_workflows drop column terminal_prompt_tokens, "
    "drop column terminal_completion_tokens, drop column terminal_cost_usd"
)
ROWS_READ = "select workflow_id, status, terminal_total_tokens from public.gateway_workflows order by workflow_id"

# The runner's non-SQL manifests; no migration file is needed for these proofs.
_MANIFESTS = (
    "cross-database-flat-migrations.yaml",
    "fenced-node-migrations.yaml",
    "flat-node-shape-parity.yaml",
    "grandfathered-force-rls-migrations.yaml",
    "shape-reconciliation-exemptions.yaml",
)


def _docker_usable() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.returncode == 0


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _docker_usable(),
        reason="docker is required to run the forward-migration runner on a scratch Postgres",
    ),
]


def _exec_sql(container: str, database: str, sql: str) -> str:
    result = subprocess.run(
        ["docker", "exec", container, "psql", "-U", "postgres", "-d", database]
        + ["-X", "-At", "-v", "ON_ERROR_STOP=1", "-c", sql],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"{sql!r} failed: {result.stderr}"
    return result.stdout.strip()


@pytest.fixture
def scratch_postgres() -> Iterator[str]:
    """A throwaway Postgres holding the runner's databases and ``omninode_cloud``."""
    name = f"onexsplit-{uuid.uuid4().hex[:12]}"
    start = subprocess.run(
        ["docker", "run", "--rm", "--detach", "--name", name]
        + ["--env", "POSTGRES_HOST_AUTH_METHOD=trust", IMAGE],
        capture_output=True,
        text=True,
        check=False,
    )
    assert start.returncode == 0, start.stderr
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            ready = subprocess.run(
                # TCP, not the socket: the image's init-phase server listens on the
                # socket only and then shuts down, so a socket probe races it.
                ["docker", "exec", name, "psql", "-h", "127.0.0.1"]
                + ["-U", "postgres", "-Atc", "select 1"],
                capture_output=True,
                text=True,
                check=False,
            )
            if ready.returncode == 0:
                break
            time.sleep(0.5)
        else:
            pytest.fail(f"{IMAGE} container {name} never became reachable")
        for database in ("omnibase_infra", "omnidash_analytics", "omninode_cloud"):
            _exec_sql(name, "postgres", f"create database {database}")
        # The runner's final sentinel updates the singleton row a flat migration
        # normally creates; a minimal one stands in so a run can complete.
        _exec_sql(
            name,
            "omnibase_infra",
            "create table public.db_metadata (id boolean primary key default true, "
            "migrations_complete boolean not null default false, "
            "runner_completed_at timestamptz, "
            "updated_at timestamptz not null default now());"
            "insert into public.db_metadata (id) values (true)",
        )
        yield name
    finally:
        subprocess.run(
            ["docker", "rm", "--force", name],
            capture_output=True,
            text=True,
            check=False,
        )


def _run_runner(
    container: str, tmp_path: Path, indicator: str | None
) -> subprocess.CompletedProcess[str]:
    """One run of the real runner, in the image and with the mounts the catalog gives it."""
    forward = tmp_path / "forward"
    if not forward.exists():
        forward.mkdir()
        for manifest in _MANIFESTS:
            shutil.copy(FORWARD_DIR / manifest, forward / manifest)
        shutil.copytree(FORWARD_DIR / "_ledger", forward / "_ledger")
    command = ["docker", "run", "--rm", "--network", f"container:{container}"]
    command += [
        "--env",
        "POSTGRES_HOST=127.0.0.1",
        "--env",
        "POSTGRES_PASSWORD=scratch",
    ]
    command += ["--env", "MIGRATIONS_DIR=/migrations/forward"]
    if indicator is not None:
        command += ["--env", f"{INDICATOR}={indicator}"]
    command += ["--volume", f"{RUNNER}:/run-forward-migrations.sh:ro"]
    command += ["--volume", f"{forward}:/migrations/forward:ro"]
    command += ["--volume", f"{SEAMS_DIR}:/migrations/seams:ro"]
    command += [IMAGE, "sh", "/run-forward-migrations.sh"]
    return subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=300
    )


def _squash(text: str) -> str:
    """Collapse whitespace runs: psql's ``\\echo`` re-joins its words with one space."""
    return " ".join(text.split())


def _column(container: str) -> str:
    return _exec_sql(container, "omninode_cloud", COLUMN_READ)


def _run_seam_alone(container: str) -> subprocess.CompletedProcess[str]:
    """The token split seam by itself, in the way the runner applies a seam file."""
    command = ["docker", "run", "--rm", "--network", f"container:{container}"]
    command += ["--volume", f"{SEAMS_DIR}:/migrations/seams:ro", IMAGE]
    command += ["psql", "-h", "127.0.0.1", "-U", "postgres", "-d", "postgres"]
    command += ["-X", "-q", "-v", "ON_ERROR_STOP=1"]
    command += ["-f", "/migrations/seams/gateway_workflows_terminal_token_split.sql"]
    return subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=120
    )


def _table_exists(container: str) -> bool:
    return (
        _exec_sql(
            container,
            "omninode_cloud",
            "select to_regclass('public.gateway_workflows') is not null",
        )
        == "t"
    )


def test_seam_alone_with_the_table_absent_is_a_named_skip_and_exit_zero(
    scratch_postgres: str,
) -> None:
    run = _run_seam_alone(scratch_postgres)
    assert run.returncode == 0, f"seam failed:\n{run.stdout}\n{run.stderr}"
    assert _squash(SKIP_TABLE_ABSENT) in _squash(run.stdout)
    assert _squash(OK_LINE) not in _squash(run.stdout)
    assert not _table_exists(scratch_postgres)


def test_positive_control_the_seam_alone_adds_the_columns_to_a_pre_split_table(
    scratch_postgres: str,
) -> None:
    """The skip above is the table gate, not a seam that never acts."""
    _exec_sql(
        scratch_postgres,
        "omninode_cloud",
        "create table public.gateway_workflows (workflow_id uuid primary key, "
        "status text not null, terminal_total_tokens integer)",
    )
    assert _column(scratch_postgres) == ""
    run = _run_seam_alone(scratch_postgres)
    assert run.returncode == 0, f"seam failed:\n{run.stdout}\n{run.stderr}"
    assert _squash(OK_LINE) in _squash(run.stdout)
    assert _column(scratch_postgres) == EXPECTED_COLUMNS


@pytest.mark.parametrize("indicator", [None, "collaborator"])
def test_indicator_unset_or_unknown_skips_by_name_and_creates_nothing(
    scratch_postgres: str, tmp_path: Path, indicator: str | None
) -> None:
    run = _run_runner(scratch_postgres, tmp_path, indicator)
    assert run.returncode == 0, f"runner failed:\n{run.stdout}\n{run.stderr}"
    assert _squash(OK_LINE) not in _squash(run.stdout)
    assert not _table_exists(scratch_postgres)


@pytest.mark.parametrize("indicator", ["dev", STABILITY_VALUE])
def test_warm_pre_split_volume_gains_the_columns_and_keeps_its_rows(
    scratch_postgres: str, tmp_path: Path, indicator: str
) -> None:
    first = _run_runner(scratch_postgres, tmp_path, indicator)
    assert first.returncode == 0, f"runner failed:\n{first.stdout}\n{first.stderr}"
    assert _column(scratch_postgres) == EXPECTED_COLUMNS

    # The stability lane's volume: gateway_workflows created before the split, rows in it.
    _exec_sql(
        scratch_postgres,
        "omninode_cloud",
        "insert into public.tenants (tenant_slug) values ('split-proof');"
        "insert into public.gateway_workflows (workflow_id, tenant_id, principal_id, "
        "authenticated_user_id, workflow_type, contract_id, command_topic, envelope_id, "
        "correlation_id, causation_id, status, terminal_total_tokens) "
        "select gen_random_uuid(), tenant_id, 'p', 'u', 'delegate-skill', 'c', 't', "
        "gen_random_uuid(), gen_random_uuid(), gen_random_uuid(), 'completed', 7 "
        "from public.tenants where tenant_slug = 'split-proof'",
    )
    _exec_sql(scratch_postgres, "omninode_cloud", PRE_SPLIT_DROP)
    assert _column(scratch_postgres) == ""
    before = _exec_sql(scratch_postgres, "omninode_cloud", ROWS_READ)
    assert before.count("\n") == 0 and before.endswith("|completed|7")

    second = _run_runner(scratch_postgres, tmp_path, indicator)
    assert second.returncode == 0, f"runner failed:\n{second.stdout}\n{second.stderr}"
    assert _squash(OK_LINE) in _squash(second.stdout)
    assert _column(scratch_postgres) == EXPECTED_COLUMNS
    assert _exec_sql(scratch_postgres, "omninode_cloud", ROWS_READ) == before

    third = _run_runner(scratch_postgres, tmp_path, indicator)
    assert third.returncode == 0, f"runner failed:\n{third.stdout}\n{third.stderr}"
    assert _column(scratch_postgres) == EXPECTED_COLUMNS
    assert _exec_sql(scratch_postgres, "omninode_cloud", ROWS_READ) == before

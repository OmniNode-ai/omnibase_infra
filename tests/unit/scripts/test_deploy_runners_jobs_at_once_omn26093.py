# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""How many test jobs run at once on a lab machine is a settings store value (OMN-26093).

The count was the general pool's ``expected_count`` in ``config/runner_fleet.yaml``, so changing it for a trial meant a
change to a file. A host row that sets ``jobs_at_once_from_store`` now takes it from the store at deploy time,
a store that cannot answer refuses the deploy by the key's name, and a value below the runners still running is refused by their names.

The assertions run the real script in ``--dry-run`` against the real fleet config, with ``ssh`` replaced by a stub that
answers the store read, and read the rendered ``compose up`` line.
"""

from __future__ import annotations

import os
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_host import (
    ModelRunnerFleetHost,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
CONFIG = REPO_ROOT / "config" / "runner_fleet.yaml"


def _row() -> ModelRunnerFleetHost:
    rows = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["hosts"]
    declared = [r for r in rows if r.get("jobs_at_once_from_store")]
    assert declared, "no fleet row asks for its jobs at once from the settings store"
    return ModelRunnerFleetHost.model_validate(declared[0])


#: The name the fake host declares for itself; the store key is this, upper-cased, and the setting's name.
HOST_NAME = "lab-a"
KEY = "LAB_A_RUNNER_JOBS_AT_ONCE"


def _executable(path: Path, body: str) -> None:
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _dry_run(
    tmp_path: Path,
    stored: str | None,
    *flags: str,
    config: Path = CONFIG,
    running: str = "",
) -> subprocess.CompletedProcess[str]:
    """Run the deploy against a fake host whose store holds ``stored`` under :data:`KEY`, or nothing.

    ``ssh`` runs the script's own remote text with that host's home, so the key name it asks the store for is real.
    """
    home = tmp_path / "home"
    reader = (
        home
        / ".omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect"
    )
    reader.mkdir(parents=True, exist_ok=True)
    (home / ".omnibase/.env").write_text(
        f"ONEX_LEDGER_HOST_NAME={HOST_NAME}\n", encoding="utf-8"
    )
    held = {} if stored is None else {KEY: stored}
    (reader / "runtime_host_store_env.py").write_text(
        textwrap.dedent(f"""\
            import sys
            name, _, key = sys.argv[-1].partition("=")
            held = {held!r}
            if key not in held:
                sys.exit(1)
            print(f"export {{name}}={{held[key]}}")
            """),
        encoding="utf-8",
    )
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    _executable(
        bindir / "ssh",
        f'case "$*" in *RUNNER_JOBS_AT_ONCE*) HOME={home} exec bash -c "${{@: -1}}" ;; '
        f'*"docker ps"*) printf "%s\\n" {running!r} ;; esac',
    )
    _executable(bindir / "rsync", "exit 0")
    _executable(bindir / "scp", "exit 0")
    _executable(bindir / "gh", "echo '{\"runners\":[]}'")
    env = dict(os.environ)
    env.pop("ONEX_LEDGER_HOST_NAME", None)
    env["PATH"] = f"{bindir}:{env.get('PATH', '')}"
    env["RUNNER_FLEET_CONFIG_PATH"] = str(config)
    return subprocess.run(
        ["bash", str(SCRIPT), f"--host={_row().host}", "--dry-run", *flags],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _services(stdout: str) -> list[str]:
    """The service of every ``compose up`` the dry run would send: one per runner it would stand up."""
    services = [
        line.split()[-1]
        for line in stdout.splitlines()
        if "docker compose" in line and "up -d" in line
    ]
    assert services, f"no compose up line in dry-run output:\n{stdout}"
    return services


def test_the_stored_value_sets_the_general_pool(tmp_path: Path) -> None:
    row = _row()
    others = sum(pool.expected_count for pool in row.pools)
    jobs = others + row.expected_count - 1
    result = _dry_run(tmp_path, str(jobs))
    assert result.returncode == 0, result.stdout + result.stderr
    assert _services(result.stdout) == [
        f"{row.runner_name_prefix}-{n}" for n in range(1, row.expected_count)
    ]


@pytest.mark.parametrize("stored", [None, "many", ""])
def test_a_store_without_a_number_refuses_by_name(
    tmp_path: Path, stored: str | None
) -> None:
    result = _dry_run(tmp_path, stored)
    assert result.returncode != 0, result.stdout
    assert KEY in result.stderr
    assert "up -d" not in result.stdout


def test_a_number_the_declared_runners_cannot_make_is_refused(tmp_path: Path) -> None:
    row = _row()
    others = sum(pool.expected_count for pool in row.pools)
    # ``others`` leaves the general pool empty, which no deploy path can stand up.
    for jobs in (others - 1, others, others + row.expected_count + 1):
        result = _dry_run(tmp_path, str(jobs))
        assert result.returncode != 0, result.stdout
        assert f"{KEY}={jobs} cannot be run" in result.stderr
        assert "up -d" not in result.stdout


def test_a_pool_that_is_not_named_keeps_its_declared_count(tmp_path: Path) -> None:
    """Control: a further pool of the same host reads nothing from the store."""
    pool = _row().pools[0]
    result = _dry_run(tmp_path, None, f"--pool={pool.runner_name_prefix}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_services(result.stdout)) == pool.expected_count


def _one_below(row: ModelRunnerFleetHost) -> tuple[str, str]:
    """A stored value that leaves the last general runner surplus, and that runner."""
    others = sum(pool.expected_count for pool in row.pools)
    return str(others + row.expected_count - 1), (
        f"{row.runner_name_prefix}-{row.expected_count}"
    )


def test_a_row_that_does_not_ask_reads_nothing(tmp_path: Path) -> None:
    """Control: the ask is the fleet row's; with it removed the row's count stands."""
    declared = CONFIG.read_text(encoding="utf-8")
    ask = "    jobs_at_once_from_store: true\n"
    assert ask in declared
    config = tmp_path / "runner_fleet.yaml"
    config.write_text(declared.replace(ask, ""), encoding="utf-8")
    result = _dry_run(tmp_path, None, config=config)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_services(result.stdout)) == _row().expected_count


def test_a_value_below_the_running_runners_is_refused_by_name(tmp_path: Path) -> None:
    jobs, surplus = _one_below(_row())
    result = _dry_run(tmp_path, jobs, running=surplus)
    assert result.returncode != 0, result.stdout
    assert surplus in result.stderr
    assert f"{KEY}={jobs}" in result.stderr
    assert "up -d" not in result.stdout


def test_a_rolling_deploy_rolls_only_the_stored_number(tmp_path: Path) -> None:
    row = _row()
    jobs, surplus = _one_below(row)
    token = tmp_path / "token"
    token.write_text("placeholder\n", encoding="utf-8")
    token.chmod(0o600)
    result = _dry_run(tmp_path, jobs, "--rolling", f"--token-file={token}")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    plan = next(line for line in output.splitlines() if "would roll" in line)
    assert f"{row.runner_name_prefix}-{row.expected_count - 1}" in plan
    assert surplus not in plan

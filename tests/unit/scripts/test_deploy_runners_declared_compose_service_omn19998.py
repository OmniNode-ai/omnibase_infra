# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""deploy-runners.sh reads a host row's compose file and service prefix (OMN-19998).

The script derived the compose service ``<runner_name_prefix>-<N>`` and the file
``docker-compose.runners-<prefix>.yml`` from the host row, so a service renamed
to a host-neutral name was not found. The row now declares ``compose_file`` and
``compose_service_prefix``; a row that declares neither keeps the derived names.

The assertions run the real script in ``--dry-run`` against a fleet config and
read the rendered ``compose up`` line, which is the string ``ssh`` would run.
"""

from __future__ import annotations

import os
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest

from omnibase_infra.observability.runner_health.model_runner_fleet_host import (
    ModelRunnerFleetHost,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "deploy-runners.sh"
REAL_CONFIG = REPO_ROOT / "config" / "runner_fleet.yaml"


@pytest.fixture
def stub_bin(tmp_path: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for tool, out in (
        ("ssh", ""),
        ("rsync", ""),
        ("scp", ""),
        ("gh", "echo '{\"runners\":[]}'"),
    ):
        path = bindir / tool
        path.write_text(
            "#!/usr/bin/env bash\n" + textwrap.dedent(out) + "\nexit 0\n",
            encoding="utf-8",
        )
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return bindir


def _declared_row() -> tuple[str, str]:
    """(host, runner_name_prefix) of the row that declares a compose service prefix."""
    row = prefix = ""
    for line in REAL_CONFIG.read_text(encoding="utf-8").splitlines():
        if line.startswith("  - host:"):
            row = line.split(":", 1)[1].strip()
        if line.startswith("    runner_name_prefix:"):
            prefix = line.split(":", 1)[1].strip()
        if line.strip().startswith("compose_service_prefix:"):
            return row, prefix
    raise AssertionError("no host row declares compose_service_prefix")


def _declared_host() -> str:
    return _declared_row()[0]


def _dry_run(bindir: Path, config: Path) -> str:
    env = dict(os.environ)
    env["PATH"] = f"{bindir}:{env.get('PATH', '')}"
    env["RUNNER_FLEET_CONFIG_PATH"] = str(config)
    result = subprocess.run(
        ["bash", str(SCRIPT), f"--host={_declared_host()}", "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _compose_up_line(stdout: str) -> str:
    for line in stdout.splitlines():
        if "docker compose" in line and "up -d" in line:
            return line
    raise AssertionError(f"no compose up line in dry-run output:\n{stdout}")


def test_declared_service_prefix_names_the_compose_service(
    stub_bin: Path,
) -> None:
    line = _compose_up_line(_dry_run(stub_bin, REAL_CONFIG))
    assert line.rstrip().endswith(" verify-runner-1")
    assert "docker-compose.runners-omnipc2-verify-runner.yml" in line


def test_undeclared_row_keeps_the_derived_service_name(
    stub_bin: Path, tmp_path: Path
) -> None:
    """Known bad for the declaration: with the two fields removed the derived
    name returns, which the compose file no longer declares."""
    lines = [
        line
        for line in REAL_CONFIG.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith(("compose_file:", "compose_service_prefix:"))
    ]
    config = tmp_path / "runner_fleet.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    line = _compose_up_line(_dry_run(stub_bin, config))
    assert line.rstrip().endswith(f" {_declared_row()[1]}-1")


def test_the_host_row_model_accepts_the_declared_fields() -> None:
    host = ModelRunnerFleetHost(
        host="host-a",
        arch="amd64",
        runner_name_prefix="pfx-verify-runner",
        expected_count=1,
        classes=("verify",),
        compose_file="docker-compose.runners-pfx-verify-runner.yml",
        compose_service_prefix="verify-runner",
    )
    assert host.compose_service_prefix == "verify-runner"
    with pytest.raises(ValueError):
        ModelRunnerFleetHost(
            host="host-a",
            arch="amd64",
            runner_name_prefix="p",
            expected_count=1,
            classes=("verify",),
            compose_file="../escape.yml",
        )

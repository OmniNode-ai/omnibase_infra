# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy's runner count entry, run as the deploy script runs it (OMN-26093).

The entry, the handler, the deploy node's SSH transport and the committed fleet config are real; only ``ssh`` is a
stand-in on ``PATH``, so no host is reached.
"""

from __future__ import annotations

import importlib
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_host import (
    ModelRunnerFleetHost,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "config/runner_fleet.yaml"
CONTRACT = REPO_ROOT / "src/omnibase_infra/nodes/node_deploy_runners/contract.yaml"
KEY = "LAB_A_RUNNER_JOBS_AT_ONCE"


def _row() -> ModelRunnerFleetHost:
    hosts = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["hosts"]
    return ModelRunnerFleetHost.model_validate(
        next(r for r in hosts if r.get("jobs_at_once_from_store"))
    )


def _entry(tmp_path: Path, ssh_body: str) -> subprocess.CompletedProcess[str]:
    ssh = tmp_path / "ssh"
    ssh.write_text(f"#!/usr/bin/env bash\n{ssh_body}\n", encoding="utf-8")
    ssh.chmod(ssh.stat().st_mode | stat.S_IEXEC)
    env = dict(os.environ)
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '')}"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_infra.nodes.node_deploy_runners.runtime_runner_jobs_at_once",
            str(CONFIG),
            _row().host,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_contract_routes_the_read_to_the_handler() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    route = next(
        entry
        for entry in contract["handler_routing"]["handlers"]
        if entry["operation"] == "runner.jobs-at-once.read"
    )
    handler = getattr(
        importlib.import_module(route["handler"]["module"]), route["handler"]["name"]
    )
    assert handler().handler_type is not None


def test_the_stored_value_is_answered_over_the_node_ssh_transport(
    tmp_path: Path,
) -> None:
    row = _row()
    jobs = sum(pool.expected_count for pool in row.pools) + row.expected_count
    result = _entry(tmp_path, f"echo key={KEY}; echo export RUNNER_JOBS_AT_ONCE={jobs}")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{row.expected_count} {row.expected_count}\n"


def test_a_host_that_cannot_be_reached_is_refused(tmp_path: Path) -> None:
    result = _entry(tmp_path, "exit 255")
    assert result.returncode == 1
    assert "<HOST>_RUNNER_JOBS_AT_ONCE" in result.stderr
    assert result.stdout == ""


def test_a_failed_store_read_is_refused_even_with_a_value_printed(
    tmp_path: Path,
) -> None:
    result = _entry(
        tmp_path,
        f"echo key={KEY}; echo export RUNNER_JOBS_AT_ONCE=1; echo store_read_failed=1",
    )
    assert result.returncode == 1
    assert KEY in result.stderr

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Public-repo monitor workflow placement (OMN-26941).

The four monitor workflows must pass the public runner placement validator
because omnibase_infra is a public repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

FILES = (
    "dev-lane-liveness.yml",
    "dev-lane-staleness.yml",
    "lane-census-refresh.yml",
    "dlq-depth-monitor.yml",
)


def run_validator(paths: list[Path]) -> subprocess.CompletedProcess[str]:
    """Run the public runner placement validator against *paths*."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "omnibase_core.validation.validator_public_runner_placement",
            "--repo",
            "omnibase_infra",
            "--visibility",
            "public",
            *map(str, paths),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_validator_reports_no_error_for_the_four_monitor_workflows() -> None:
    """The four monitor workflows pass the public runner placement check."""
    paths = [WORKFLOWS / name for name in FILES]
    result = run_validator(paths)
    assert result.returncode == 0, (
        f"Validator failed:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )
    combined = result.stdout + result.stderr
    assert "ERROR" not in combined, f"Unexpected ERROR in output:\n{combined}"


def test_validator_refuses_a_self_hosted_label(tmp_path: Path) -> None:
    """Positive control: a self-hosted label in a public repo is rejected."""
    bad_dir = tmp_path / ".github" / "workflows"
    bad_dir.mkdir(parents=True)
    bad_file = bad_dir / "bad.yml"
    bad_file.write_text(
        "name: bad\n"
        "on: push\n"
        "jobs:\n"
        "  test:\n"
        "    runs-on: [self-hosted, omnibase-ci]\n"
        "    steps:\n"
        "      - run: echo hi\n",
        encoding="utf-8",
    )
    result = run_validator([bad_file])
    assert result.returncode == 1
    combined = result.stdout + result.stderr
    assert "self_hosted_in_public" in combined


@pytest.mark.parametrize("name", FILES)
def test_validator_refuses_each_monitor_workflow_with_a_self_hosted_job(
    name: str,
    tmp_path: Path,
) -> None:
    """Each monitor workflow is rejected when a job uses a self-hosted label."""
    real = WORKFLOWS / name
    loaded = yaml.safe_load(real.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    jobs = loaded["jobs"]
    assert jobs
    first_job = next(iter(jobs))
    jobs[first_job]["runs-on"] = ["self-hosted", "omnibase-ci"]

    bad_dir = tmp_path / ".github" / "workflows"
    bad_dir.mkdir(parents=True)
    bad_file = bad_dir / name
    bad_file.write_text(
        yaml.safe_dump(loaded, default_flow_style=False),
        encoding="utf-8",
    )
    result = run_validator([bad_file])
    assert result.returncode == 1, (
        f"Validator should have rejected {name} with a self-hosted job:\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )

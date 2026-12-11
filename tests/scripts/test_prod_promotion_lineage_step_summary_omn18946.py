# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The lineage-check job writes its refusal to the run summary (OMN-18946 AC-1).

The guard prints its typed refusal to stderr only. The workflow step that runs
it must also append the outcome token and detail to ``GITHUB_STEP_SUMMARY``.
The test runs the workflow step's own shell against a real git clone with the
guard script substituted by its absolute path.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOW = _REPO / ".github/workflows/prod-promotion-lineage.yml"
_GUARD = _REPO / "scripts/check_prod_promotion_lineage.py"
_STEP = "Enforce clean + promoted source"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        env=scrub_git_location_env(),
    )


def _clone(tmp_path: Path) -> Path:
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "-q", "--bare", "--initial-branch=main")
    seed = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-q", "--initial-branch=main")
    for key, val in (
        ("user.email", "t@omninode.ai"),
        ("user.name", "T"),
        ("commit.gpgsign", "false"),
    ):
        _git(seed, "config", key, val)
    (seed / "file.txt").write_text("v1\n", encoding="utf-8")
    _git(seed, "add", "file.txt")
    _git(seed, "commit", "-q", "-m", "initial")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-q", "origin", "main")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    return clone


def _step_script() -> str:
    doc = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))
    for step in doc["jobs"]["lineage-check"]["steps"]:
        if step.get("name") == _STEP:
            return str(step["run"])
    raise AssertionError(f"step {_STEP!r} not found")


def _run_step(clone: Path, summary: Path) -> subprocess.CompletedProcess[str]:
    script = _step_script().replace(
        "python scripts/check_prod_promotion_lineage.py",
        f"{sys.executable} {_GUARD}",
    )
    assert str(_GUARD) in script, "step no longer runs the guard"
    env = scrub_git_location_env(os.environ)
    env["GITHUB_STEP_SUMMARY"] = str(summary)
    return subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=clone,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.unit
def test_refusal_reaches_step_summary_and_keeps_exit_code(tmp_path: Path) -> None:
    clone = _clone(tmp_path)
    (clone / "file.txt").write_text("dirty\n", encoding="utf-8")
    summary = tmp_path / "summary.md"
    result = _run_step(clone, summary)
    assert result.returncode == 1
    assert "dirty_tree" in result.stderr
    text = summary.read_text(encoding="utf-8")
    assert "dirty_tree" in text
    assert "file.txt" in text


@pytest.mark.unit
def test_pass_records_ok_and_no_refusal(tmp_path: Path) -> None:
    """Positive control: a clean promoted clone records OK, not a refusal."""
    clone = _clone(tmp_path)
    summary = tmp_path / "summary.md"
    result = _run_step(clone, summary)
    assert result.returncode == 0, result.stderr
    text = summary.read_text(encoding="utf-8")
    assert "OK" in text
    assert "dirty_tree" not in text

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A scheduled ci.yml run resolves a base for the changed-SQL gate (OMN-25640).

The daily ``schedule`` run of ci.yml (OMN-26826) has no ``pull_request.base.sha``,
``merge_group.base_sha`` or push ``event.before``. The trusted changed-SQL step of
``Application Database Domain Enforcement`` therefore handed
``scripts/ci/check_application_database_sql.py`` an empty base, which raised
``no usable base revision for changed-SQL linting`` and failed ``CI Summary`` on
dev head 4606d5ce (run 49985200194).

A step that runs only on ``schedule`` resolves the newest first-parent commit older
than 24 hours and the trusted step falls back to it, so the daily run lints the SQL
that landed since the previous daily run. The script is a baselined file that may
only shrink, so the resolution lives in the workflow step, and this test runs the
step's own shell body against a real repository.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).parents[2]
_STEP_ID = "scheduled-sql-base"
_HOUR = 3600


def _job_steps() -> list[dict[str, Any]]:
    workflow = yaml.safe_load(
        (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["application-database-domain-enforcement"]
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def _base_step() -> dict[str, Any]:
    matches = [step for step in _job_steps() if step.get("id") == _STEP_ID]
    assert len(matches) == 1, f"expected one step with id {_STEP_ID!r}"
    return matches[0]


def _trusted_step() -> dict[str, Any]:
    matches = [
        step
        for step in _job_steps()
        if str(step.get("name", "")).endswith("(trusted)")
        and "check_application_database_sql.py" in str(step.get("run", ""))
    ]
    assert len(matches) == 1
    return matches[0]


def _git(repository: Path, *arguments: str, **extra_env: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env=scrub_git_location_env({**os.environ, **extra_env}),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit(repository: Path, name: str, committed_at: int) -> str:
    (repository / name).write_text("SELECT 1;\n", encoding="utf-8")
    _git(repository, "add", ".")
    stamp = f"{committed_at} +0000"
    _git(
        repository,
        "-c",
        "user.name=OMN-25640 proof",
        "-c",
        "user.email=omn-25640@example.invalid",
        "commit",
        "-m",
        name,
        GIT_COMMITTER_DATE=stamp,
        GIT_AUTHOR_DATE=stamp,
    )
    return _git(repository, "rev-parse", "HEAD")


def _run_base_step(repository: Path, tmp_path: Path) -> tuple[int, str, str]:
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    result = subprocess.run(
        ["bash", "-e", "-c", str(_base_step()["run"])],
        cwd=repository,
        env=scrub_git_location_env({**os.environ, "GITHUB_OUTPUT": str(output)}),
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, output.read_text(encoding="utf-8"), result.stdout


def _repository(
    tmp_path: Path, *, ages_in_hours: tuple[int, ...]
) -> tuple[Path, list[str]]:
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "--initial-branch=dev")
    now = int(time.time())
    commits = [
        _commit(repository, f"c{index}.sql", now - age * _HOUR)
        for index, age in enumerate(ages_in_hours)
    ]
    return repository, commits


def test_the_base_step_runs_only_on_a_schedule_event() -> None:
    assert "github.event_name == 'schedule'" in str(_base_step()["if"])


def test_the_base_step_is_ordered_before_the_trusted_sql_step() -> None:
    steps = _job_steps()
    assert steps.index(_base_step()) < steps.index(_trusted_step())


def test_the_trusted_step_falls_back_to_the_scheduled_base() -> None:
    expression = str(_trusted_step()["env"]["APPLICATION_SQL_BASE_REVISION"])
    assert f"steps.{_STEP_ID}.outputs.revision" in expression
    assert expression.index("github.event.before") < expression.index(
        f"steps.{_STEP_ID}.outputs.revision"
    )


def test_the_base_step_picks_the_newest_commit_older_than_24_hours(
    tmp_path: Path,
) -> None:
    repository, commits = _repository(tmp_path, ages_in_hours=(40, 30, 10, 1))
    returncode, github_output, _stdout = _run_base_step(repository, tmp_path)
    assert returncode == 0
    assert github_output.strip() == f"revision={commits[1]}"


def test_the_base_step_refuses_a_history_younger_than_24_hours(
    tmp_path: Path,
) -> None:
    repository, _commits = _repository(tmp_path, ages_in_hours=(10, 1))
    returncode, github_output, stdout = _run_base_step(repository, tmp_path)
    assert returncode != 0
    assert github_output == ""
    assert "no commit older than 24 hours" in stdout

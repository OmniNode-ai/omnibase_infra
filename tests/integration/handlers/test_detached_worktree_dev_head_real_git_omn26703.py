# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Real-git proof that a detached build worktree reads dev from origin/dev (OMN-26703).

The deploy agent builds from a detached worktree, where ``@{upstream}`` names nothing.
This drives the production readers through real ``git`` subprocesses against a clone
whose worktree is detached, with no fake runner.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)
from omnibase_infra.nodes.node_dev_roll_events_effect import runtime_dev_roll_events


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


def _detached_worktree(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x", encoding="utf-8")
    _git(repo, "add", "src/a.py")
    _git(repo, "commit", "-q", "-m", "merge (#1)")
    sha = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/dev", sha)
    _git(repo, "checkout", "-q", "--detach", sha)
    return repo, sha


def test_real_git_detached_worktree_reads_origin_dev_head(tmp_path: Path) -> None:
    repo, sha = _detached_worktree(tmp_path)

    assert caller._tracked_head(repo, 30.0) == sha


def test_real_git_detached_worktree_names_the_runtime_merge(tmp_path: Path) -> None:
    repo, _sha = _detached_worktree(tmp_path)
    since = runtime_dev_roll_events.datetime.fromtimestamp(
        0, tz=runtime_dev_roll_events.UTC
    )

    merged = runtime_dev_roll_events.read_runtime_merge(
        repo, runtime_dev_roll_events.DEV_HEAD_REF, since
    )

    assert merged is not None

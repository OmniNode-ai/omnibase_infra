# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overdue dev merge build dates a merge by its pull request's merge time (OMN-23655).

THE RECORD
----------
omnibase_infra#6546 was committed 2026-12-06T00:19:24Z by the merge queue and merged
01:10:38Z. The overdue check dated it by the commit and asked for a build at 01:22Z, 51
minutes before the merge was due. Here the commit is 70 minutes old and the merge 20
minutes old, with a 3600 second window: due by the commit, not due by the merge.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

pytestmark = pytest.mark.unit

_NOW = datetime.now(UTC)
real = caller._idle_settings
_COMMIT_AGE = timedelta(minutes=70)
_MERGE_AGE = timedelta(minutes=20)


class _Sender:
    def publish_event(self, event: object) -> None:
        pass

    def send_command(self, command: object) -> str:
        return "published"


def _clone(path: Path) -> str:
    path.mkdir()
    stamp = (_NOW - _COMMIT_AGE).isoformat()
    ambient = {**os.environ, "GIT_COMMITTER_DATE": stamp, "GIT_AUTHOR_DATE": stamp}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            check=True,
            capture_output=True,
            text=True,
            env=scrub_git_location_env(ambient),
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    target = path / "src/omnibase_infra/nodes/x.py"
    target.parent.mkdir(parents=True)
    target.write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "feat: runtime change (#6546)")
    return git("rev-parse", "HEAD")


@pytest.fixture
def merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    sha = _clone(tmp_path / "omnibase_infra")
    state = tmp_path / "state"
    state.mkdir()
    execution = SimpleNamespace(
        STATE_DIR=str(state),
        REPO_DIR=str(tmp_path / "omnibase_infra"),
        AGENT_CLONE_ROOT=str(Path(__file__).resolve().parents[3]),
        _sibling_clone=lambda repository: tmp_path / repository,
    )
    monkeypatch.setattr(caller, "_agent", lambda: execution)
    monkeypatch.setattr(caller, "AgentDevMergeSender", lambda *_a: _Sender())
    monkeypatch.setattr(caller, "_TRACKED_HEAD", "HEAD")
    monkeypatch.setattr(
        caller, "_composed_repositories", lambda _e: ("omnibase_infra",)
    )
    return SimpleNamespace(sha=sha, tmp=tmp_path)


def _outcome(sha: str) -> tuple[str, str]:
    decisions = caller.check_overdue_dev_merges(force=True)
    assert decisions is not None
    decision = {d.merge_sha: d for d in decisions}[sha]
    return decision.outcome, decision.reason


def test_a_merge_with_no_pr_state_is_dated_by_its_commit(
    merge: SimpleNamespace,
) -> None:
    assert _outcome(merge.sha)[0] == "REQUEST"


def test_a_merge_queue_commit_older_than_the_merge_is_not_due_until_merge_plus_window(
    merge: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = merge.tmp / "pr-state.json"
    merged = (_NOW - _MERGE_AGE).strftime("%Y-%m-%dT%H:%M:%SZ")
    state.write_text(
        json.dumps({"merges": {"omnibase_infra#6546": {"merged_at": merged}}})
    )
    monkeypatch.setattr(
        caller,
        "_idle_settings",
        lambda: {**real(), "dev_merge_pr_state_path": str(state)},
    )
    outcome, _reason = _outcome(merge.sha)
    assert outcome == "WAIT"


def test_a_merge_whose_pull_request_merged_over_the_window_ago_is_due(
    merge: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = merge.tmp / "pr-state.json"
    merged = (_NOW - timedelta(minutes=65)).strftime("%Y-%m-%dT%H:%M:%SZ")
    state.write_text(
        json.dumps({"merges": {"omnibase_infra#6546": {"mergedAt": merged}}})
    )
    monkeypatch.setattr(
        caller,
        "_idle_settings",
        lambda: {**real(), "dev_merge_pr_state_path": str(state)},
    )
    assert _outcome(merge.sha)[0] == "REQUEST"


def test_an_unreadable_pr_state_falls_back_to_the_commit_time(
    merge: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = merge.tmp / "pr-state.json"
    state.write_text("not json")
    monkeypatch.setattr(
        caller,
        "_idle_settings",
        lambda: {**real(), "dev_merge_pr_state_path": str(state)},
    )
    assert _outcome(merge.sha)[0] == "REQUEST"

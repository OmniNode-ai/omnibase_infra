# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overdue dev merge check dates a merge by its pull request merge time, end to end (OMN-23655).

Unlike the unit test, nothing here replaces the reader's settings function: the settings
come from the node's own ``contract.yaml``, so a contract that stops declaring
``dev_merge_pr_state_path`` fails this test. The checkout is a real git repository and the
pr-state file is a real file on disk.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

_NODE = Path(caller.__file__).parent
_NOW = datetime.now(UTC)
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
        AGENT_CLONE_ROOT=str(_NODE.parents[3]),
        _sibling_clone=lambda repository: tmp_path / repository,
    )
    monkeypatch.setattr(caller, "_agent", lambda: execution)
    monkeypatch.setattr(caller, "AgentDevMergeSender", lambda *_a: _Sender())
    monkeypatch.setattr(caller, "_TRACKED_HEAD", "HEAD")
    monkeypatch.setattr(
        caller, "_composed_repositories", lambda _e: ("omnibase_infra",)
    )
    return SimpleNamespace(sha=sha, tmp=tmp_path)


def _outcome(sha: str) -> str:
    decisions = caller.check_overdue_dev_merges(force=True)
    assert decisions is not None
    return {d.merge_sha: d for d in decisions}[sha].outcome


def test_the_node_contract_declares_the_pr_state_setting() -> None:
    contract = yaml.safe_load((_NODE / "contract.yaml").read_text(encoding="utf-8"))
    assert "dev_merge_pr_state_path" in contract["settings"]


def test_the_contract_settings_date_a_merge_queue_commit_by_the_pull_merge_time(
    merge: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = merge.tmp / "pr-state.json"
    merged = (_NOW - _MERGE_AGE).strftime("%Y-%m-%dT%H:%M:%SZ")
    state.write_text(
        json.dumps({"merges": {"omnibase_infra#6546": {"merged_at": merged}}})
    )
    declared = caller._idle_settings()
    monkeypatch.setattr(
        caller,
        "_idle_settings",
        lambda: {**declared, "dev_merge_pr_state_path": str(state)},
    )
    assert _outcome(merge.sha) == "WAIT"


def test_with_the_contract_default_the_merge_is_dated_by_its_commit(
    merge: SimpleNamespace,
) -> None:
    assert _outcome(merge.sha) == "REQUEST"

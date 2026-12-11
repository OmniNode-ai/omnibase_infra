# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A deferred dev build row names when the build may start and how long the merge has waited (OMN-26703).

Recorded rows of 2026-12-07: a runtime merge at 02:13Z, its build queued at 04:00:45Z. The
deferral rows in between read ``reason=deploy_gate`` with ``earliest_start=unknown``: nothing
named the recreate decision's next recreate time, and nothing read the merge's age. These
tests drive the agent's idle converge against a gate that refuses, and the row writer against
the recorded times. Select them with ``-k deferral_row_names_time``.
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.agent import JOB_READING
from deploy_agent.executor import load_dev_boot_guard

from .test_dev_merge_build_decision_trigger_row_omn26431 import (
    _dev_agent,
    _fake_append,
    _rows,
)
from .test_idle_converge_omn19509 import HEAD, RUNNING

pytestmark = pytest.mark.unit

runtime_mod = load_dev_boot_guard(JOB_READING)
HOLD_FILE = "dev_recreate_hold_until.txt"

MERGED = datetime(2026, 12, 7, 2, 13, tzinfo=UTC)
QUEUED = datetime(2026, 12, 7, 4, 0, 45, tzinfo=UTC)
NEXT_RECREATE = datetime(2026, 12, 7, 3, 5, tzinfo=UTC)
SHA = "c" * 40


@pytest.fixture
def route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The agent's append route (the variables the node contract names) and a state dir."""
    command, sink = _fake_append(tmp_path)
    settings = runtime_mod.load_settings(agent_mod)
    monkeypatch.setenv(settings["append_command_env"], command)
    monkeypatch.setenv(settings["host_name_env"], "lab-host")
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    (tmp_path / "agent-state").mkdir()
    runtime_mod._refs.clear()
    runtime_mod._not_routed_read.clear()
    return sink


class _RefusingGate:
    """A recreate window that holds the ask until ``NEXT_RECREATE``."""

    def __init__(self) -> None:
        self.last_decision = SimpleNamespace(
            reason=SimpleNamespace(value="window_spent"),
            next_recreate_at=NEXT_RECREATE,
        )

    def allow(self, requested_by: str, observed_last: object = None) -> bool:
        return False


def test_deferral_row_names_time_earliest_start_is_the_next_recreate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    agent = _dev_agent(tmp_path, monkeypatch)
    agent.__dict__["_recreate_gate"] = _RefusingGate()
    # In the agent the job store lives in STATE_DIR, where the window gate leaves its hold.
    monkeypatch.setattr(agent_mod, "STATE_DIR", Path(agent.job_store.state_dir))

    agent._maybe_idle_converge()

    rows = [r for r in _rows(route, "omnimarket") if r.get("result") == "deferred"]
    assert len(rows) == 1, f"no deferred row reached the ledger: {rows}"
    assert rows[0]["reason"] == "deploy_gate"
    assert rows[0]["earliest_start"] == "2026-12-07T03:05:00Z"


def test_deferral_row_names_time_a_load_gate_hold_keeps_earliest_start_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    """Control: a hold the recreate window did not make names no recreate time."""
    agent = _dev_agent(tmp_path, monkeypatch)
    agent.__dict__["_recreate_gate"] = _RefusingGate()
    agent._load_gate = SimpleNamespace(
        check=lambda: SimpleNamespace(
            verdict=agent_mod.EnumLoadGateVerdict.DEFER, describe=lambda: "busy"
        )
    )

    agent._maybe_idle_converge()

    rows = [r for r in _rows(route, "omnimarket") if r.get("result") == "deferred"]
    assert len(rows) == 1
    assert rows[0]["earliest_start"] == "unknown"


def _defer(monkeypatch: pytest.MonkeyPatch, merged_at: datetime, now: datetime) -> None:
    monkeypatch.setattr(
        runtime_mod, "_oldest_unbuilt_merge_at", lambda *a, **k: merged_at
    )
    runtime_mod._refs["omnimarket"] = (SHA, RUNNING)
    (Path(agent_mod.STATE_DIR) / HOLD_FILE).write_text(
        NEXT_RECREATE.isoformat(), encoding="utf-8"
    )
    runtime_mod.record_deferred("omnimarket", SHA, now)


def test_deferral_row_names_time_a_merge_past_an_hour_reads_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    _git_stub(monkeypatch)
    _defer(monkeypatch, MERGED, QUEUED)

    row = _rows(route, "omnimarket")[0]
    assert row["oldest_unbuilt_merge_age_s"] == str(
        int((QUEUED - MERGED).total_seconds())
    )
    assert row["oldest_unbuilt_merge_age_s"] == "6465"
    assert row["verdict"] == "NOT_WORKING"
    assert row["cause"] == "deploy_gate-held-until-2026-12-07T03:05:00Z"


def test_deferral_row_names_time_a_merge_inside_an_hour_reads_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    _git_stub(monkeypatch)
    _defer(monkeypatch, MERGED, MERGED + timedelta(minutes=37))

    row = _rows(route, "omnimarket")[0]
    assert row["oldest_unbuilt_merge_age_s"] == "2220"
    assert row["verdict"] == "WORKING"
    assert "cause" not in row


def test_deferral_row_names_time_crossing_the_hour_writes_a_second_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    _git_stub(monkeypatch)
    _defer(monkeypatch, MERGED, MERGED + timedelta(minutes=37))
    _defer(monkeypatch, MERGED, MERGED + timedelta(minutes=38))
    _defer(monkeypatch, MERGED, MERGED + timedelta(minutes=61))
    _defer(monkeypatch, MERGED, MERGED + timedelta(minutes=62))

    verdicts = [r["verdict"] for r in _rows(route, "omnimarket")]
    assert verdicts == ["WORKING", "NOT_WORKING"]


def test_deferral_row_names_time_an_unread_merge_age_states_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: Path
) -> None:
    _git_stub(monkeypatch)
    monkeypatch.setattr(runtime_mod, "_oldest_unbuilt_merge_at", lambda *a, **k: None)
    runtime_mod._refs["omnimarket"] = (SHA, RUNNING)
    (Path(agent_mod.STATE_DIR) / HOLD_FILE).write_text(
        NEXT_RECREATE.isoformat(), encoding="utf-8"
    )
    runtime_mod.record_deferred("omnimarket", SHA, QUEUED)

    row = _rows(route, "omnimarket")[0]
    assert row["result"] == "deferred"
    for cell in ("oldest_unbuilt_merge_age_s", "verdict", "cause"):
        assert cell not in row


def _git_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """The class read of the changed paths: unread, so the row is a runtime row."""
    real = subprocess.run

    def run(argv: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(argv, list) and argv[:1] == ["git"] and "diff" in argv:
            return subprocess.CompletedProcess(argv, 128, "", "no clone here")
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)


def test_deferral_row_names_time_the_oldest_unbuilt_commit_is_read_from_git(
    tmp_path: Path,
) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    shas = []
    for index, stamp in enumerate(
        ("2026-12-07T01:00:00Z", MERGED.isoformat(), "2026-12-07T03:30:00Z")
    ):
        (tmp_path / "f").write_text(str(index), encoding="utf-8")
        subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True, env=env)
        subprocess.run(["git", "-C", str(tmp_path), "add", "f"], check=True, env=env)
        subprocess.run(
            ["git", "-C", str(tmp_path), "commit", "-q", "-m", f"c{index}"],
            check=True,
            env={**env, "GIT_COMMITTER_DATE": stamp, "GIT_AUTHOR_DATE": stamp},
        )
        shas.append(
            subprocess.run(
                ["git", "-C", str(tmp_path), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    found = runtime_mod._oldest_unbuilt_merge_at(tmp_path, shas[0], shas[2], 30.0)
    assert found == MERGED
    assert (
        runtime_mod._oldest_unbuilt_merge_at(tmp_path, shas[2], shas[2], 30.0) is None
    )
    assert runtime_mod._oldest_unbuilt_merge_at(None, shas[0], shas[2], 30.0) is None

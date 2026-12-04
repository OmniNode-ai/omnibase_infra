# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: an overdue sibling merge is judged by the sibling; the clocks survive a re-exec.

THE RECORD, 2026-12-02 10:53Z: an overdue build for an omnimarket merge carried the infra
ref the lane already ran, so the lineage fence called it contained and no build ran, while the
running build had started BEFORE the omnimarket merge. And a self-update re-exec reset
``_dev_lag_behind_since`` and the idle clock, so an overdue lane read as freshly behind.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.agent import CLOCKS_FILENAME, _read_clocks
from deploy_agent.events import EnumLineageVerdict, ModelRebuildRequested
from deploy_agent.lineage_fence import ModelRunningBuild, decide_lineage

from .test_idle_converge_omn19509 import HEAD, RUNNING, _agent
from .test_stale_overdue_refused_at_accept_omn26316 import (
    BUILT,
    OVERDUE,
    TRACKING,
    _command,
    contains,
)

pytestmark = pytest.mark.unit

MERGE_AT = datetime(2026, 12, 2, 10, 53, tzinfo=UTC)


def _sibling_command(merge_at: datetime | None = MERGE_AT) -> ModelRebuildRequested:
    base = _command(BUILT)
    return base.model_copy(
        update={"merge_repository": "omnimarket", "merge_at": merge_at}
    )


def _decide(cmd: ModelRebuildRequested, running: ModelRunningBuild) -> Any:
    return decide_lineage(
        cmd,
        read_running_build=lambda: running,
        contains=contains,
        resolve_ref=None,
        tracking_ref=TRACKING,
        published_at=None,
        overdue_references=lambda: [BUILT],
    )


def _running(started: datetime | None, workspace: bool = True) -> ModelRunningBuild:
    return ModelRunningBuild(
        infra_ref=BUILT, started_at=started, workspace_sourced=workspace
    )


def test_requested_equals_running_infra_ref_but_older_build_is_not_contained() -> None:
    """The 10:53Z case: same infra ref, a newer omnimarket merge, the build predates it."""
    decision = _decide(_sibling_command(), _running(MERGE_AT - timedelta(minutes=5)))
    assert decision.verdict is EnumLineageVerdict.ROLLBACK_DECLARED
    assert not decision.verdict.supersedes


def test_a_build_started_at_or_after_the_merge_is_contained() -> None:
    assert (
        _decide(_sibling_command(), _running(MERGE_AT)).verdict
        is EnumLineageVerdict.CONTAINED
    )
    assert (
        _decide(_sibling_command(), _running(MERGE_AT + timedelta(minutes=1))).verdict
        is EnumLineageVerdict.CONTAINED
    )


@pytest.mark.parametrize(
    "running",
    [_running(None), _running(MERGE_AT + timedelta(hours=1), workspace=False)],
)
def test_an_unprovable_sibling_build_is_not_contained(
    running: ModelRunningBuild,
) -> None:
    assert _decide(_sibling_command(), running).verdict is (
        EnumLineageVerdict.ROLLBACK_DECLARED
    )


def test_a_sibling_command_with_no_merge_time_is_not_contained() -> None:
    cmd = _sibling_command(merge_at=None)
    assert _decide(cmd, _running(MERGE_AT + timedelta(hours=1))).verdict is (
        EnumLineageVerdict.ROLLBACK_DECLARED
    )


def test_an_infra_overdue_command_keeps_the_ref_judgement() -> None:
    cmd = _command(BUILT)
    assert cmd.requested_by == OVERDUE
    assert _decide(cmd, _running(None)).verdict is EnumLineageVerdict.CONTAINED


# --- the clocks ---------------------------------------------------------------------------

BOUND = timedelta(minutes=20)
LONG_AGO = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


def test_a_restart_keeps_the_stored_older_behind_since(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "agent-state"
    state.mkdir()
    (state / CLOCKS_FILENAME).write_text(
        json.dumps(
            {
                "behind_since": {"omnibase_infra": LONG_AGO.isoformat()},
                "idle_since": None,
            }
        )
    )
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=False)
    assert agent._dev_lag_behind_since["omnibase_infra"] == LONG_AGO

    from deploy_agent.idle_converge import ModelIdleConvergeInputs, decide

    now = LONG_AGO + timedelta(hours=1)
    lag = ModelIdleConvergeInputs(
        now=now,
        repository="omnibase_infra",
        routed_elsewhere=False,
        job_active=False,
        last_activity=now,
        running_ref=RUNNING,
        head_ref=HEAD,
        probe_blocker=None,
        windows_error=None,
        attempted_heads=frozenset(),
        behind_since=agent._dev_lag_behind_since["omnibase_infra"],
        max_lag=BOUND,
    )
    assert lag.waited(lag.max_lag)
    assert decide(lag).verdict.value == "converge"


def test_clocks_are_written_and_reloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=False)
    agent._dev_lag_behind_since["omnimarket"] = LONG_AGO
    agent._idle_converge_started_at = LONG_AGO
    agent._save_clocks()
    assert (agent_mod.STATE_DIR / CLOCKS_FILENAME).exists()

    again = _agent(tmp_path, monkeypatch, omnimarket_to_202=False)
    assert again._dev_lag_behind_since["omnimarket"] == LONG_AGO
    assert _read_clocks()[1] == LONG_AGO


def test_a_corrupt_clock_file_starts_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "agent-state"
    state.mkdir()
    (state / CLOCKS_FILENAME).write_text("{not json")
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=False)
    assert agent._dev_lag_behind_since == {}

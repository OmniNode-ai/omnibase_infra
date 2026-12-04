# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: a superseded request built nothing, so it never restarts the idle clock.

THE RECORD, 2026-12-02: superseded records are born terminal with ``completed_at`` set to the
moment of the supersession, and ``JobStore.last_completed_at`` counted them, so a queue of
coalesced requests kept the 960 s idle clock fresh and the dev build never converged.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from deploy_agent.idle_converge import EnumIdleConvergeVerdict
from deploy_agent.job_state import JobStore

from .test_idle_converge_omn19509 import QUIET, _agent

pytestmark = pytest.mark.unit

SHA = "c" * 40


def _record(store: JobStore, ago: timedelta, status: str) -> None:
    cid = uuid4()
    if status == "superseded":
        job = store.record_superseded(
            cid,
            {"requested_by": "test"},
            superseded_by_sha=SHA,
            superseded_by_correlation_id=uuid4(),
            reason="superseded in a test",
        )
    else:
        store.accept(cid, {"requested_by": "test"})
        job = store.complete(cid, "success")
    store._save(job.model_copy(update={"completed_at": QUIET - ago}))


def test_a_superseded_record_30s_ago_leaves_the_last_real_completion_2h_ago(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=True)
    _record(agent.job_store, timedelta(hours=2), "success")
    _record(agent.job_store, timedelta(seconds=30), "superseded")

    assert agent.job_store.last_completed_at() == QUIET - timedelta(hours=2)
    decision = agent._decide_idle_converge("omnimarket", QUIET)
    assert decision.verdict is EnumIdleConvergeVerdict.CONVERGE


def test_a_success_30s_ago_is_still_recent_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=True)
    _record(agent.job_store, timedelta(hours=2), "success")
    _record(agent.job_store, timedelta(seconds=30), "success")

    decision = agent._decide_idle_converge("omnimarket", QUIET)
    assert decision.verdict is EnumIdleConvergeVerdict.RECENTLY_ACTIVE

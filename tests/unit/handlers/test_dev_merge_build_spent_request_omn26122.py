# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev build request that produced no build is spent and is sent again (OMN-26122).

THE RECORD
----------
2026-12-02 on h201: the agent requested the build for omnimarket merge d4225e0e at 00:29Z,
the job (f99baa2f) ended ``superseded`` at once, and the merge stayed overdue. Every tick
after that logged ``status=skipped reason=already_requested`` until an unrelated merge
(fe27dbe4) came due at 01:30Z, because the record of the request was never expired.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnibase_infra.handlers.handler_dev_merge_build_overdue import request_id_for
from omnibase_infra.models.model_overdue_dev_merge_job import ModelOverdueDevMergeJob
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)

from .test_dev_merge_build_one_request_omn26316 import (
    _SETTINGS,
    _decision,
    _history,
    _Sender,
)

pytestmark = pytest.mark.unit

_SPENT = {**_SETTINGS, "dev_merge_build_rerequest_seconds": 1800}
_OLD = time.time() - 3600


_jobs: list[ModelOverdueDevMergeJob] = []


def _send(execution: SimpleNamespace, shas: list[str]) -> None:
    caller._request_overdue_builds(
        execution,
        _SPENT,
        [_decision(shas[-1])],
        {shas[-1]: "merge (#3)"},
        context=caller.OverdueContext(tuple(_jobs), {}),
    )


def _job(
    request_id: str, status: str, accepted_at: datetime
) -> ModelOverdueDevMergeJob:
    return ModelOverdueDevMergeJob.model_validate(
        {
            "job_id": request_id,
            "runtime_lane": "dev",
            "accepted_at": accepted_at,
            "status": status,
            "git_ref": "a" * 40,
            "requested_by": "agent/overdue-dev-merge-build",
        }
    )


@pytest.fixture(autouse=True)
def _clear_jobs() -> None:
    _jobs.clear()


@pytest.fixture
def sender(monkeypatch: pytest.MonkeyPatch) -> _Sender:
    for relative in caller._OVERDUE_MODULES:
        caller._load(relative)
    fake = _Sender()
    monkeypatch.setattr(caller, "AgentDevMergeSender", lambda *_a: fake)
    monkeypatch.setattr(caller, "_TRACKED_HEAD", "HEAD")
    return fake


def _state(execution: SimpleNamespace, request_id: str, sent_at: float | None) -> None:
    state = Path(execution.STATE_DIR)
    (state / caller._REQUESTED_KEYS).write_text(request_id + "\n")
    if sent_at is not None:
        (state / caller._REQUESTED_AT).write_text(json.dumps({request_id: sent_at}))


def test_a_request_whose_job_was_superseded_is_sent_again(
    tmp_path: Path, sender: _Sender
) -> None:
    execution, shas = _history(tmp_path)
    request_id = str(request_id_for("omnibase_infra", shas[-1]))
    _state(execution, request_id, _OLD)
    _jobs.append(_job(request_id, "superseded", datetime.now(UTC) - timedelta(hours=1)))
    _send(execution, shas)
    assert len(sender.commands) == 1


def test_a_request_that_never_became_a_job_is_sent_again(
    tmp_path: Path, sender: _Sender
) -> None:
    execution, shas = _history(tmp_path)
    _state(execution, str(request_id_for("omnibase_infra", shas[-1])), _OLD)
    _send(execution, shas)
    assert len(sender.commands) == 1


def test_a_request_with_no_send_time_is_spent(tmp_path: Path, sender: _Sender) -> None:
    execution, shas = _history(tmp_path)
    _state(execution, str(request_id_for("omnibase_infra", shas[-1])), None)
    _send(execution, shas)
    assert len(sender.commands) == 1


def test_a_fresh_request_is_not_sent_twice(tmp_path: Path, sender: _Sender) -> None:
    execution, shas = _history(tmp_path)
    _state(execution, str(request_id_for("omnibase_infra", shas[-1])), time.time())
    _send(execution, shas)
    assert sender.commands == []


def test_a_job_still_on_the_agent_keeps_its_request(
    tmp_path: Path, sender: _Sender
) -> None:
    execution, shas = _history(tmp_path)
    request_id = str(request_id_for("omnibase_infra", shas[-1]))
    _state(execution, request_id, _OLD)
    _jobs.append(
        _job(request_id, "in_progress", datetime.now(UTC) - timedelta(hours=1))
    )
    _send(execution, shas)
    assert sender.commands == []


def test_a_job_that_just_ended_unbuilt_waits_out_the_window(
    tmp_path: Path, sender: _Sender
) -> None:
    execution, shas = _history(tmp_path)
    request_id = str(request_id_for("omnibase_infra", shas[-1]))
    _state(execution, request_id, _OLD)
    _jobs.append(
        _job(request_id, "superseded", datetime.now(UTC) - timedelta(minutes=1))
    )
    _send(execution, shas)
    assert sender.commands == []


def test_the_sent_request_renews_its_time(tmp_path: Path, sender: _Sender) -> None:
    execution, shas = _history(tmp_path)
    request_id = str(request_id_for("omnibase_infra", shas[-1]))
    _state(execution, request_id, _OLD)
    _send(execution, shas)
    sent = json.loads((Path(execution.STATE_DIR) / caller._REQUESTED_AT).read_text())
    assert sent[request_id] > _OLD + 3000


def test_the_node_contract_declares_the_window() -> None:
    import yaml

    contract = yaml.safe_load(
        (Path(caller.__file__).parent / "contract.yaml").read_text(encoding="utf-8")
    )
    assert contract["settings"]["dev_merge_build_rerequest_seconds"] == 1800

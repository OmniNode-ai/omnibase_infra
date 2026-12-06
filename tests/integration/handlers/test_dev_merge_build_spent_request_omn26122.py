# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A spent dev merge build request is sent again, read from the real node contract (OMN-26122).

The window comes from the shipped node contract, and the request record is
real files on disk, so the expiry is exercised end to end rather than with
an injected setting.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_dev_merge_build_overdue import request_id_for
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)
from tests.unit.handlers.test_dev_merge_build_one_request_omn26316 import (
    _decision,
    _history,
    _Sender,
)

pytestmark = pytest.mark.integration


def _settings() -> dict[str, Any]:
    contract = yaml.safe_load(
        (Path(caller.__file__).parent / "contract.yaml").read_text(encoding="utf-8")
    )
    return dict(contract["settings"])


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sent_at: float) -> _Sender:
    for relative in caller._OVERDUE_MODULES:
        caller._load(relative)
    fake = _Sender()
    monkeypatch.setattr(caller, "AgentDevMergeSender", lambda *_a: fake)
    monkeypatch.setattr(caller, "_TRACKED_HEAD", "HEAD")
    execution, shas = _history(tmp_path)
    request_id = str(request_id_for("omnibase_infra", shas[-1]))
    state = Path(execution.STATE_DIR)
    (state / caller._REQUESTED_KEYS).write_text(request_id + "\n")
    (state / caller._REQUESTED_AT).write_text(f'{{"{request_id}": {sent_at}}}')
    caller._request_overdue_builds(
        execution,
        _settings(),
        [_decision(shas[-1])],
        {shas[-1]: "merge (#3)"},
        context=caller.OverdueContext((), {}),
    )
    return fake


def test_a_request_older_than_the_contract_window_is_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = int(_settings()["dev_merge_build_rerequest_seconds"])
    sender = _run(tmp_path, monkeypatch, time.time() - window - 600)
    assert len(sender.commands) == 1


def test_a_request_inside_the_contract_window_is_not_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sender = _run(tmp_path, monkeypatch, time.time())
    assert sender.commands == []

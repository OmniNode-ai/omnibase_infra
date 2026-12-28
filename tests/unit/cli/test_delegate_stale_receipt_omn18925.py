# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An in-flight receipt whose client process ended is closed (OMN-18925 AC21)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.cli import cli_delegate
from omnibase_infra.handlers.store_delegate_stale_receipt import close_stale_receipts

pytestmark = pytest.mark.unit

_RUN = "11111111-1111-4111-8111-111111111111"
_CORRELATION = "22222222-2222-4222-8222-222222222222"


def _ended_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    process.wait()
    return process.pid


def _file_receipt(state_root: Path, writer_pid: int) -> Path:
    path = state_root / "runs" / _RUN / "receipt.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "run_id": _RUN,
                "correlation_id": _CORRELATION,
                "terminal_class": "in_flight",
                "status": "pending",
                "terminal_recorded": False,
                "writer_pid": writer_pid,
                "written_at": (datetime.now(UTC) - timedelta(seconds=90)).isoformat(),
            }
        ),
        encoding="utf-8",
    )
    return path


def _file_workflow_result(receipt: Path, *, result: str, correlation_id: str) -> None:
    (receipt.parent / "workflow_result.json").write_text(
        json.dumps(
            {
                "run_id": _RUN,
                "result": result,
                "terminal_payload": {
                    "payload": {"correlation_id": correlation_id, "status": result}
                },
            }
        ),
        encoding="utf-8",
    )


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_stale_receipt_is_closed_naming_the_seconds(tmp_path: Path) -> None:
    path = _file_receipt(tmp_path, _ended_pid())

    assert close_stale_receipts(tmp_path) == (_RUN,)

    receipt = _read(path)
    assert receipt["terminal_class"] == "client_ended"
    assert receipt["status"] == "failed"
    seconds = receipt["seconds_since_dispatch"]
    assert isinstance(seconds, int)
    assert 90 <= seconds < 150
    assert str(receipt["failure_reason"]).startswith("client ended before recording")
    assert f"{seconds} s after dispatch" in str(receipt["failure_reason"])


@pytest.mark.parametrize(
    ("result", "status"), [("completed", "success"), ("failed", "failed")]
)
def test_the_outcome_comes_from_workflow_result(
    tmp_path: Path, result: str, status: str
) -> None:
    path = _file_receipt(tmp_path, _ended_pid())
    _file_workflow_result(path, result=result, correlation_id=_CORRELATION)

    close_stale_receipts(tmp_path)

    receipt = _read(path)
    assert receipt["status"] == status
    assert receipt["workflow_result"] == result


def test_another_runs_terminal_is_not_taken_as_the_outcome(tmp_path: Path) -> None:
    path = _file_receipt(tmp_path, _ended_pid())
    _file_workflow_result(path, result="completed", correlation_id="someone-else")

    close_stale_receipts(tmp_path)

    receipt = _read(path)
    assert receipt["status"] == "failed"
    assert "workflow_result" not in receipt


def test_a_receipt_of_a_live_client_is_left_as_it_is(tmp_path: Path) -> None:
    path = _file_receipt(tmp_path, os.getpid())
    before = path.read_text(encoding="utf-8")

    assert close_stale_receipts(tmp_path) == ()
    assert path.read_text(encoding="utf-8") == before


def test_the_next_delegate_run_closes_the_stale_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _file_receipt(tmp_path, _ended_pid())

    class _StopAfterClosingError(Exception):
        pass

    def _stop(**_kwargs: object) -> None:
        raise _StopAfterClosingError

    monkeypatch.setattr(cli_delegate, "check_omnimarket_drift", _stop)

    with pytest.raises(_StopAfterClosingError):
        cli_delegate.run_delegate(
            prompt="research the routing architecture",
            task_type=None,
            max_tokens=None,
            state_root=tmp_path,
            timeout=1,
            verbose=False,
            emit_socket=tmp_path / "no-daemon.sock",
        )

    assert _read(path)["terminal_class"] == "client_ended"

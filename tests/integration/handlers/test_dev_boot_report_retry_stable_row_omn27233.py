# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration: a retried dev boot STATUS row is the same row, so the ledger answers it (OMN-27233).

Dev job 04bbd833 (2026-12-10) left one incident whose STATUS the agent re-sent every thirty
seconds and the ledger refused every time. The bus binding read ``state=healthy
pending_outbox=0`` throughout: that line is the append command's own tick on stderr, not the
refusal. The refusal was the receipt on stdout (exit 65): the request id the incident derives
is stable, the first send reached the ledger and lost its answer (exit 75), and each retry
carried a new delivery stamp, so the ledger held a different row under that id.

The stand-in below keeps the ledger's request-id digest: the first call stores the row and
answers nothing, a later call with the same row is a duplicate, a later call with another row
under that id is refused with exit 65.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod

from omnibase_infra.models.model_dev_boot_report_config import (
    ModelDevBootReportConfig,
)

pytestmark = pytest.mark.integration

guard_mod = executor_mod.load_dev_boot_guard()

_LEDGER = """\
import json, sys
from pathlib import Path

store = Path({store!r})
request_id = sys.argv[sys.argv.index("--request-id") + 1]
row = sys.stdin.read().strip()
sys.stderr.write("bus-binding lane=dev binding=durable state=healthy pending_outbox=0\\n")
held = json.loads(store.read_text()) if store.exists() else {{}}
if request_id not in held:
    held[request_id] = row
    store.write_text(json.dumps(held))
    print(json.dumps({{"request_id": request_id, "status": "pending"}}))
    sys.exit(75)
if held[request_id] == row:
    print(json.dumps({{"request_id": request_id, "status": "duplicate", "exit_code": 0}}))
    sys.exit(0)
print(json.dumps({{
    "request_id": request_id,
    "status": "refused",
    "exit_code": 65,
    "message": "request id " + request_id + " already belongs to different rows or principal",
}}))
sys.exit(65)
"""


def _incident(root: Path) -> Path:
    path = root / "incident-04bbd833.json"
    executor_mod._atomic_write_private_json(
        path,
        {
            "job": "04bbd833-a0c6-4737-abff-ce156815adbb",
            "commit": "a" * 40,
            "error": "work ledger: no answer within 30s",
            "project": "omnibase-infra",
            "restored_revision": "b" * 40,
            "recovery_verified": True,
            "at": "2026-12-10T18:06:07Z",
            "ledger_pending": True,
            "exception_pending": False,
        },
    )
    return path


def _ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    store = tmp_path / "ledger-held.json"
    script = tmp_path / "append.py"
    script.write_text(_LEDGER.format(store=str(store)), encoding="utf-8")
    monkeypatch.setenv("ONEX_LEDGER_WRITE_VIA", "bus")
    monkeypatch.setenv(
        "ONEX_LEDGER_BUS_APPEND_COMMAND", f"{sys.executable} {script} --bus-lane dev"
    )
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "h-test")

    def routed(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=20, check=False
        )

    monkeypatch.setattr(executor_mod, "_run", routed)
    return store


def _stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter(f"2026-12-10T18:{minute:02d}:00Z" for minute in range(10, 50))
    monkeypatch.setattr(executor_mod, "_dev_boot_timestamp", lambda: next(ticks))


def _config(tmp_path: Path) -> ModelDevBootReportConfig:
    return ModelDevBootReportConfig(
        registry_root=tmp_path,
        plugin_dir=tmp_path / "plugin",
        ledger_via_bus=True,
        pass_seconds=30.0,
        abandon_after_seconds=7 * 24 * 3600.0,
    )


def test_retry_after_a_lost_answer_is_the_same_row_and_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "reports"
    path = _incident(root)
    store = _ledger(tmp_path, monkeypatch)
    _stamps(monkeypatch)
    config = _config(tmp_path)

    guard_mod.deliver_reports(root, execution=executor_mod, config=config)
    assert json.loads(path.read_text())["ledger_pending"] is True
    guard_mod.deliver_reports(root, execution=executor_mod, config=config)

    assert json.loads(path.read_text())["ledger_pending"] is False
    assert len(json.loads(store.read_text())) == 1


def test_refusal_log_names_the_exit_code_and_the_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Positive control: a row that does differ is refused, and the log says why, not the tick."""
    row = "2026-12-10T18:10:00Z | STATUS | lane=l | req=r | a"
    _ledger(tmp_path, monkeypatch)
    request_id = "0ce9dd79-9eef-5deb-a5b5-13a0746b6969"

    def send(text: str) -> bool:
        return guard_mod._append_status_over_bus(
            executor_mod, text, lane="l", request_id=request_id
        )

    with caplog.at_level(logging.WARNING):
        assert send(row) is False
        assert send(row.replace("| a", "| b")) is False

    assert "refused: exit 75" in caplog.text
    assert "status=pending" in caplog.text
    assert "exit 65" in caplog.text
    assert "status=refused" in caplog.text
    assert "already belongs to different rows" in caplog.text
    assert "pending_outbox=0" not in caplog.text

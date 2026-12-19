# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration: a failed ledger proof leaves the runtime up and its STATUS is delivered (OMN-27233).

The dev lane's bus binding reads ``state=healthy pending_outbox=0`` when the append command
runs. The incident a failed post-roll ledger proof leaves behind is reported on that binding:
the append is sent and the ledger acknowledges it, so the incident leaves the pending set.
The failure type is new in this change; on the merge base it does not exist, so the guard
neither records ``runtime_left_running`` nor reaches the append.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from deploy_agent import executor as executor_mod

from omnibase_infra.models.model_dev_boot_report_config import (
    ModelDevBootReportConfig,
)
from tests.unit.handlers.test_handler_dev_boot_guard_companion_lane import (
    NEW_REVISION,
    _family,
    _guard,
    _Host,
    _incident,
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
store.write_text(json.dumps({{request_id: row}}))
print(json.dumps({{"request_id": request_id, "status": "accepted", "exit_code": 0}}))
"""


def test_proof_failure_leaves_the_runtime_and_its_status_is_acknowledged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host()
    guard = _guard(host, tmp_path)
    with pytest.raises(guard_mod.DevBootRecoveryError, match="work ledger"):
        with guard.protect("job-ledger", "c" * 40, lambda error: None):
            host.containers = _family(NEW_REVISION)
            raise guard_mod.DevLedgerProofFailedError(
                "work ledger: no answer within 30s on each of 3 attempts"
            )
    assert not host.restored
    incident = dict(_incident(host, tmp_path))
    incident["at"] = "2026-12-19T00:09:00Z"
    assert incident["runtime_left_running"] is True
    assert incident["ledger_pending"] is True

    root = tmp_path / "reports"
    path = root / "incident-job-ledger.json"
    executor_mod._atomic_write_private_json(path, incident)

    store = tmp_path / "ledger-held.json"
    script = tmp_path / "append.py"
    script.write_text(_LEDGER.format(store=str(store)), encoding="utf-8")
    monkeypatch.setenv("ONEX_LEDGER_WRITE_VIA", "bus")
    monkeypatch.setenv(
        "ONEX_LEDGER_BUS_APPEND_COMMAND", f"{sys.executable} {script} --bus-lane dev"
    )
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "h-test")
    monkeypatch.setattr(
        executor_mod,
        "_run",
        lambda argv, **kwargs: subprocess.run(
            argv, capture_output=True, text=True, timeout=20, check=False
        ),
    )
    monkeypatch.setattr(
        executor_mod, "_dev_boot_timestamp", lambda: "2026-12-19T00:10:00Z"
    )
    config = ModelDevBootReportConfig(
        registry_root=tmp_path,
        plugin_dir=tmp_path / "plugin",
        ledger_via_bus=True,
        pass_seconds=30.0,
        abandon_after_seconds=7 * 24 * 3600.0,
    )

    guard_mod.deliver_reports(root, execution=executor_mod, config=config)

    assert json.loads(path.read_text())["ledger_pending"] is False
    assert len(json.loads(store.read_text())) == 1

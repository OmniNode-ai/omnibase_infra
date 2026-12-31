# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dropped command reaches one alarm row through the committed wiring (OMN-26485).

The real consumer verifies the signature, the real node contract and routing table are
read, and the node is loaded the way the deploy agent loads it. The broker client is the
only stand-in, and the ledger append command writes to a file.
"""

from __future__ import annotations

import importlib
import json
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / "scripts/deploy-agent"))

from deploy_agent import agent as agent_mod
from deploy_agent.agent import JOB_READING
from deploy_agent.consumer import DeployConsumer
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.routing import DeployRouter, load_routing_table

pytestmark = pytest.mark.integration

_NODE = _ROOT / "src/omnibase_infra/nodes/node_deploy_job_reading_effect/contract.yaml"


def test_dropped_command_reaches_one_alarm_row_through_the_committed_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = yaml.safe_load(_NODE.read_text(encoding="utf-8"))
    [bound] = [
        entry["handler"]
        for entry in contract["handler_routing"]["handlers"]
        if entry["operation"] == "keep_routed_command_file"
    ]
    assert getattr(importlib.import_module(bound["module"]), bound["name"])
    runtime = load_dev_boot_guard(JOB_READING)
    caller = contract["settings"]["operation_callers"]["keep_routed_command_file"]
    assert callable(getattr(runtime, caller))

    state = tmp_path / "jobs"
    state.mkdir()
    rows = tmp_path / "rows.txt"
    script = tmp_path / "append.sh"
    script.write_text(f'#!/bin/sh\ncat >> "{rows}"\necho >> "{rows}"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    table = load_routing_table()
    instance = table.default_instance
    monkeypatch.setenv("ONEX_LEDGER_BUS_APPEND_COMMAND", str(script))
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "test-host")
    monkeypatch.setenv("DEPLOY_AGENT_INSTANCE", instance)
    monkeypatch.setenv("DEPLOY_AGENT_HMAC_SECRET", "integration-test-key")
    monkeypatch.setattr(agent_mod, "STATE_DIR", state)
    monkeypatch.setattr(runtime, "_alarm_last", [])

    consumer = DeployConsumer.__new__(DeployConsumer)
    consumer.consumer = Mock()
    consumer.job_store = Mock()
    consumer.job_store.state_dir = state
    consumer.allowed_lanes = frozenset({EnumRuntimeLane.DEV})
    consumer.on_rejected = None
    consumer.router = DeployRouter(table, table.instances[instance], lambda _: table)

    command = str(uuid4())
    payload = {
        "correlation_id": command,
        "requested_by": "gha/omnimarket/pr-1",
        "scope": "full",
        "runtime_lane": "dev",
        "build_source": "workspace",
        "git_ref": "a" * 40,
        "_signature": "0" * 64,
    }
    message = SimpleNamespace(
        value=payload, topic="t", partition=0, offset=7, key=None, timestamp=None
    )
    _, reason = consumer._process_message(message)
    assert reason == "invalid_signature"

    commands_file = state / contract["settings"]["routed_commands_file"]
    line = json.loads(commands_file.read_text(encoding="utf-8"))
    window = contract["settings"]["routed_command_no_job_window_seconds"]
    line["routed_at"] = (datetime.now(UTC) - timedelta(seconds=window + 60)).isoformat()
    commands_file.write_text(json.dumps(line) + "\n", encoding="utf-8")

    result = runtime.check_routed_commands(force=True)

    assert [str(alarm.correlation_id) for alarm in result.alarms] == [command]
    [row] = [r for r in rows.read_text(encoding="utf-8").splitlines() if r]
    assert f"instance={instance}" in row
    assert f"command={command}" in row
    assert commands_file.read_text(encoding="utf-8") == ""

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A command dropped by its routed instance leaves a line the alarm reads (OMN-26485).

The alarm of OMN-26485 polls ``routed-commands.jsonl``; nothing wrote that file, so a
command its routed agent dropped on its signature (the 2026-11-22 incident) raised no
alarm on a running agent.
"""

from __future__ import annotations

import json
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/deploy-agent"))

from deploy_agent import agent as agent_mod
from deploy_agent.agent import JOB_READING
from deploy_agent.consumer import DeployConsumer
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.executor import load_dev_boot_guard
from deploy_agent.routing import DeployRouter, parse_routing_table

pytestmark = pytest.mark.unit

runtime_mod = load_dev_boot_guard(JOB_READING)

TABLE = """
default_instance: dev-201
instances:
  dev-201:
    hostnames: [host-a]
    consumer_group: agent-a
  instance-b:
    hostnames: [host-b]
    consumer_group: agent-b
routes:
  - runtime_lane: dev
    requester_repository: omnimarket
    instance: instance-b
"""


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state = tmp_path / "jobs"
    state.mkdir()
    script = tmp_path / "append.sh"
    script.write_text(
        f'#!/bin/sh\ncat >> "{tmp_path / "rows.txt"}"\necho >> "{tmp_path / "rows.txt"}"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("ONEX_LEDGER_BUS_APPEND_COMMAND", str(script))
    monkeypatch.setenv("ONEX_LEDGER_HOST_NAME", "test-host")
    monkeypatch.setenv("DEPLOY_AGENT_INSTANCE", "instance-b")
    monkeypatch.setattr(
        "deploy_agent.routing.load_routing_table",
        lambda *_: parse_routing_table(TABLE),
    )
    monkeypatch.setattr(agent_mod, "STATE_DIR", state)
    monkeypatch.setattr(runtime_mod, "_alarm_last", [])
    return state


def _rows(tmp_path: Path) -> list[str]:
    sink = tmp_path / "rows.txt"
    return [r for r in sink.read_text().splitlines() if r] if sink.is_file() else []


def _consumer(state: Path, instance: str) -> DeployConsumer:
    table = parse_routing_table(TABLE)
    consumer = DeployConsumer.__new__(DeployConsumer)
    consumer.consumer = Mock()
    consumer.job_store = Mock()
    consumer.job_store.state_dir = state
    consumer.allowed_lanes = frozenset({EnumRuntimeLane.DEV})
    consumer.on_rejected = None
    consumer.router = DeployRouter(table, table.instances[instance], lambda sha: table)
    return consumer


def _drop(consumer: DeployConsumer, correlation_id: str, requested_by: str) -> str:
    """Deliver a command whose signature this agent refuses; return the reason."""
    payload = {
        "correlation_id": correlation_id,
        "requested_by": requested_by,
        "scope": "full",
        "runtime_lane": "dev",
        "build_source": "workspace",
        "git_ref": "a" * 40,
        "_signature": "0" * 64,
    }
    message = SimpleNamespace(
        value=payload, topic="t", partition=0, offset=7, key=None, timestamp=None
    )
    with patch("deploy_agent.consumer.verify_command", return_value=False):
        _, reason = consumer._process_message(message)
    assert reason is not None
    return reason


def _age(state: Path, minutes: int) -> None:
    path = state / "routed-commands.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    routed_at = (datetime.now(UTC) - timedelta(minutes=minutes)).isoformat()
    path.write_text(
        "".join(json.dumps(line | {"routed_at": routed_at}) + "\n" for line in lines)
    )


def test_routed_command_no_job_alarm_fires_for_a_command_the_routed_agent_drops(
    tmp_path: Path, state: Path
) -> None:
    command = str(uuid4())
    reason = _drop(_consumer(state, "instance-b"), command, "gha/omnimarket/pr-1")

    assert reason == "invalid_signature"
    line = json.loads((state / "routed-commands.jsonl").read_text())
    assert (line["correlation_id"], line["instance"]) == (command, "instance-b")
    inside_window = runtime_mod.check_routed_commands(force=True)
    assert inside_window.alarms == ()

    _age(state, 11)
    result = runtime_mod.check_routed_commands(force=True)

    assert [str(a.correlation_id) for a in result.alarms] == [command]
    [row] = _rows(tmp_path)
    assert "instance=instance-b" in row
    assert f"command={command}" in row


def test_routed_command_no_job_alarm_drops_an_alarmed_line_from_the_file(
    tmp_path: Path, state: Path
) -> None:
    _drop(_consumer(state, "instance-b"), str(uuid4()), "gha/omnimarket/pr-1")
    _age(state, 11)
    runtime_mod.check_routed_commands(force=True)
    second = runtime_mod.check_routed_commands(force=True)

    assert second.alarms == ()
    assert len(_rows(tmp_path)) == 1
    assert (state / "routed-commands.jsonl").read_text() == ""


def test_routed_command_no_job_alarm_keeps_a_line_whose_row_was_not_appended(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drop(_consumer(state, "instance-b"), str(uuid4()), "gha/omnimarket/pr-1")
    _age(state, 11)
    monkeypatch.delenv("ONEX_LEDGER_BUS_APPEND_COMMAND")

    result = runtime_mod.check_routed_commands(force=True)

    assert [a.outcome for a in result.alarms] == ["unappended"]
    assert len((state / "routed-commands.jsonl").read_text().splitlines()) == 1


def test_routed_command_no_job_alarm_records_nothing_for_another_instances_command(
    state: Path,
) -> None:
    _drop(_consumer(state, "dev-201"), str(uuid4()), "gha/omnimarket/pr-1")
    _drop(_consumer(state, "instance-b"), str(uuid4()), "gha/omnibase_infra/pr-2")

    assert not (state / "routed-commands.jsonl").exists()

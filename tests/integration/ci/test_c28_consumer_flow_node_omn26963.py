# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Golden and error chain events of the C28 consumer-flow node (OMN-26963).

Runs the packaged node through the generic ``onex node`` command, as the lab
schedule does, over a recorded lane observation: a healthy lane completes with a
pass verdict, a stalled subscription kind fails the node, and an unreadable observation
reads could_not_run, so the published terminal event names each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

ONEX = (sys.executable, "-m", "omnibase_core.cli.cli_commands")
RECORDED = (
    Path(__file__).resolve().parents[2]
    / "unit/nodes/node_board_probe_effect/fixtures/consumer_flow_recorded.json"
)


def _run(tmp_path: Path, observation: Any) -> tuple[int, dict[str, Any]]:
    replay = tmp_path / "observation.json"
    replay.write_text(json.dumps(observation), encoding="utf-8")
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "replay_path": str(replay),
                "record_path": str(tmp_path / "record.json"),
                "timeout_seconds": 120.0,
            }
        ),
        encoding="utf-8",
    )
    state = tmp_path / "state"
    done = subprocess.run(
        [
            *ONEX,
            "node",
            "node_c28_consumer_flow_effect",
            "--input",
            str(request),
            "--backend",
            "event_bus=inmemory",
            "--state-root",
            str(state),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    result = json.loads((state / "workflow_result.json").read_text(encoding="utf-8"))
    return done.returncode, result


def _recorded() -> dict[str, Any]:
    observed: dict[str, Any] = json.loads(RECORDED.read_text(encoding="utf-8"))
    return observed


def test_golden_healthy_lane_completes_the_node(tmp_path: Path) -> None:
    code, result = _run(tmp_path, _recorded())
    assert code == 0
    assert result["result"] == "completed"
    assert result["terminal_payload"]["outcome"] == "pass"
    assert result["terminal_payload"]["success"] is True
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["verdict"] == "pass"


def test_error_stalled_kind_fails_the_node(tmp_path: Path) -> None:
    observed = _recorded()
    for sample in observed["kinds"]["samples"]:
        sample[1].update(messages_out=0, flow_state="STALLED")
    code, result = _run(tmp_path, observed)
    assert code != 0
    assert result["result"] == "failed"
    assert result["terminal_payload"]["success"] is False
    assert result["terminal_payload"]["outcome"] == "fail"
    assert result["terminal_payload"]["failures"]


def test_error_unreadable_observation_reads_could_not_run(tmp_path: Path) -> None:
    code, result = _run(tmp_path, [])  # not an object: the probe cannot look
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"
    assert result["terminal_payload"]["success"] is False

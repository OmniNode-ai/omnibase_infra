# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Golden and error chain events of the C16 receipt-identity node (OMN-26963).

Runs the packaged node through the generic ``onex node`` command, as the lab
schedule does, over the recorded lane observations of OMN-19181: a healthy run
with a typed death completes with a pass verdict, and a dead run with no typed
cause fails the node, so the published terminal event names the red.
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
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "omn19181"


def _run(tmp_path: Path, replay_name: str) -> tuple[int, dict[str, Any]]:
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "replay_path": str(FIXTURES / replay_name),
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
            "node_c16_receipt_identity_effect",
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


def test_golden_healthy_lane_record_completes_the_node(tmp_path: Path) -> None:
    code, result = _run(tmp_path, "lane_healthy_typed_death.json")
    assert code == 0
    assert result["result"] == "completed"
    assert result["terminal_payload"]["outcome"] == "pass"
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["criterion"] == "C16"
    assert record["verdict"] == "pass"


def test_error_dead_run_with_untyped_cause_fails_the_node(tmp_path: Path) -> None:
    code, result = _run(tmp_path, "lane_dead_run_untyped_cause.json")
    assert code != 0
    assert result["result"] == "failed"
    assert result["terminal_payload"]["success"] is False
    assert result["terminal_payload"]["outcome"] == "fail"

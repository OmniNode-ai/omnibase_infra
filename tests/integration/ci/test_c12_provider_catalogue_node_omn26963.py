# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Golden and error chain events of the C12 provider-catalogue node (OMN-26963).

Runs the packaged node through the generic ``onex node`` command, as the lab
schedule does, over recorded lane observations: a healthy lane completes with a pass
verdict, and a recorded red fails the node, so the published terminal event
names it.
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
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "omn19195"


def _run(tmp_path: Path, replay: Path) -> tuple[int, dict[str, Any]]:
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "replay_path": str(replay),
                "record_path": str(tmp_path / "record.json"),
                "observe_timeout_seconds": 20.0,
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
            "node_c12_provider_catalogue_effect",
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


def test_golden_healthy_lane_completes_the_node(tmp_path: Path) -> None:
    code, result = _run(tmp_path, FIXTURES / "lane_healthy.json")
    assert code == 0
    assert result["result"] == "completed"
    assert result["terminal_payload"]["outcome"] == "pass"
    record = json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record["criterion"] == "C12"
    assert record["verdict"] == "pass"


def test_error_recorded_red_fails_the_node(tmp_path: Path) -> None:
    observed = json.loads((FIXTURES / "lane_healthy.json").read_text(encoding="utf-8"))
    observed["intake"]["glm"]["accepted"] = False
    red = tmp_path / "intake_refuses_glm.json"
    red.write_text(json.dumps(observed), encoding="utf-8")
    code, result = _run(tmp_path, red)
    assert code != 0
    assert result["result"] == "failed"
    assert result["terminal_payload"]["success"] is False
    assert result["terminal_payload"]["outcome"] == "fail"

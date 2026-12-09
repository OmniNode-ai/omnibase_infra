# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Golden and error chain events of the end-to-end chain canary node (OMN-26963).

Runs the packaged node through the generic ``onex node`` command, as the lab
schedule does, over recorded canary results: a green chain completes with a pass
verdict, a chain whose terminal never landed fails the node, and a disabled
canary reads could_not_run, so the published terminal event names each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from omnibase_infra.nodes.node_chain_canary_effect.models import (
    EnumChainCanaryVerdict,
    ModelChainCanaryResult,
)

pytestmark = pytest.mark.integration

ONEX = (sys.executable, "-m", "omnibase_core.cli.cli_commands")


def _recorded(verdict: EnumChainCanaryVerdict, detail: str) -> str:
    result = ModelChainCanaryResult(
        correlation_id=UUID("11111111-1111-4111-8111-111111111111"),
        probe_correlation_id=UUID("22222222-2222-4222-8222-222222222222"),
        verdict=verdict,
        success=verdict is EnumChainCanaryVerdict.GREEN,
        detail=detail,
    )
    return json.dumps({"result": json.loads(result.model_dump_json())})


def _run(tmp_path: Path, recorded: str) -> tuple[int, dict[str, Any]]:
    replay = tmp_path / "canary.json"
    replay.write_text(recorded, encoding="utf-8")
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"replay_path": str(replay), "timeout_seconds": 120.0}),
        encoding="utf-8",
    )
    state = tmp_path / "state"
    done = subprocess.run(
        [
            *ONEX,
            "node",
            "node_chain_canary_check_effect",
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


def test_golden_green_chain_completes_the_node(tmp_path: Path) -> None:
    code, result = _run(
        tmp_path, _recorded(EnumChainCanaryVerdict.GREEN, "terminal on the bus")
    )
    assert code == 0
    assert result["result"] == "completed"
    assert result["terminal_payload"]["outcome"] == "pass"
    assert result["terminal_payload"]["verdict"] == EnumChainCanaryVerdict.GREEN.value


def test_error_missing_terminal_fails_the_node(tmp_path: Path) -> None:
    code, result = _run(
        tmp_path,
        _recorded(EnumChainCanaryVerdict.TERMINAL_MISSING, "no terminal in budget"),
    )
    assert code != 0
    assert result["result"] == "failed"
    assert result["terminal_payload"]["success"] is False
    assert result["terminal_payload"]["outcome"] == "fail"
    assert result["terminal_payload"]["detail"] == "no terminal in budget"


def test_error_unreadable_receipt_reads_could_not_run(tmp_path: Path) -> None:
    code, result = _run(tmp_path, "not json")
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"


def test_error_disabled_canary_reads_could_not_run(tmp_path: Path) -> None:
    code, result = _run(
        tmp_path, _recorded(EnumChainCanaryVerdict.SKIPPED_DISABLED, "kill switch")
    )
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"

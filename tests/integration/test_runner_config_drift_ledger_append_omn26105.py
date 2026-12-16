# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The runner drift pass writes its STATUS row through the real ledger append command (OMN-26105).

Runs ``runtime_runner_config_drift.main`` with the ``--ledger-append-cmd`` subprocess path the cron
uses and the real fleet config; only the roll handler and the append executable are stand-ins.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.nodes.node_deploy_runners import runtime_runner_config_drift as cron

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FLEET = ROOT / "config" / "runner_fleet.yaml"


class _Handler:
    def __init__(self, drifted: bool) -> None:
        self.drifted = drifted

    async def handle(
        self, request: ModelRunnerImageRollRequest
    ) -> ModelRunnerImageRollResult:
        runner = f"{request.prefix}-1"
        if request.drift_report:
            drift = (f"{runner}=mount:/store/reader",) if self.drifted else ()
            return ModelRunnerImageRollResult(
                success=True, drifted=drift, observed=(f"{runner}=in-sync",)
            )
        return ModelRunnerImageRollResult(success=True, recreated=(runner,))


def _append_command(tmp_path: Path) -> tuple[Path, Path]:
    ledger = tmp_path / "ledger.txt"
    script = tmp_path / "append.sh"
    script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$1" >> {ledger}\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script, ledger


def _run(script: Path, drifted: bool) -> int:
    return cron.main(
        [
            "--repo-root",
            str(ROOT),
            "--fleet-config",
            str(FLEET),
            "--ledger-append-cmd",
            str(script),
        ],
        handler=_Handler(drifted),
    )


def test_drifted_pools_each_append_one_status_row_through_the_command(
    tmp_path: Path,
) -> None:
    script, ledger = _append_command(tmp_path)
    assert _run(script, drifted=True) == 0
    rows = ledger.read_text().splitlines()
    assert len(rows) == len(cron.secondary_ci_pools(FLEET)) > 0
    for row in rows:
        assert " | STATUS | " in row
        assert "ticket=OMN-26105" in row
        assert "installed=" in row and "observed=" in row


def test_in_sync_pools_append_nothing(tmp_path: Path) -> None:
    script, ledger = _append_command(tmp_path)
    assert _run(script, drifted=False) == 0
    assert not ledger.exists()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18896 integration: the installed reaper and the node reach one decision.

Installs the reaper's snapshot, runs the installed copy on a slot whose release
has been stuck past the bound, with a real append command as its alarm route,
and asks the handler the node contract names about the same slot.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.prepr_teardown_slot.stuck_release import ALARM_AFTER_S
from omnibase_infra.models.prepr_slot.model_stuck_release_request import (
    ModelStuckReleaseRequest,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "runtime_build" / "prepr_teardown_slot.py"
CONTRACT = ROOT / "src/omnibase_infra/nodes/node_prepr_teardown_slot/contract.yaml"


def _handler() -> Any:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    entry = contract["handler_routing"]["handlers"][0]["handler"]
    return getattr(importlib.import_module(entry["module"]), entry["name"])()


def test_the_installed_reaper_raises_the_alarm_the_node_says_is_due(
    tmp_path: Path,
) -> None:
    installed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "install-reaper",
            "--prefix",
            str(tmp_path / "installed"),
            "--unit-dir",
            str(tmp_path / "units"),
            "--no-enable",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    helper = json.loads(installed.stdout)["helper"]
    ledger = tmp_path / "ledger.txt"
    append = tmp_path / "append.py"
    append.write_text(
        f"import sys\nopen({str(ledger)!r}, 'a').write(sys.stdin.read() + '\\n')\n"
    )
    leases = tmp_path / "leases"
    leases.mkdir()
    (leases / "slot-1.json").write_text("not a lease")
    episode = {"holder": "run-a", "since": time.time() - ALARM_AFTER_S, "raised": False}
    stuck = leases / "slot-1.stuck.json"
    stuck.write_text(json.dumps(episode))
    env = {
        **os.environ,
        "ONEX_PREPR_LEASE_DIR": str(leases),
        "ONEX_LANE_LOCK_DIR": str(tmp_path / "locks"),
        "ONEX_LEDGER_BUS_APPEND_COMMAND": f"{sys.executable} {append}",
    }

    def request() -> ModelStuckReleaseRequest:
        return ModelStuckReleaseRequest.model_validate(
            {
                "verdict": "UNKNOWN",
                "holder": None,
                "now": time.time(),
                "episode": json.loads(stuck.read_text()),
            }
        )

    assert _handler().handle(request()).alarm_due is True
    for _ in range(2):
        subprocess.run(
            [sys.executable, helper, "reap"],
            env=env,
            capture_output=True,
            timeout=60,
            check=False,
        )
    (row,) = ledger.read_text().splitlines()
    assert "class=slot-release-stuck" in row
    assert "run-a" in row
    assert _handler().handle(request()).alarm_due is False

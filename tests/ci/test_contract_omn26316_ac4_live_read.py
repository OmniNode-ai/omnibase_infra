# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: the live AC4 read in ``contracts/OMN-26316.yaml`` is host-bound and well formed.

The read of the dev runtime container's health and of the deploy agent's job records needs
the host that runs the dev containers (h201). A hosted runner and the gate host have no
Docker there, so the item is a local Done gate item that reaches h201 through the workspace
``onex lab-work run`` on the dev bus lane at the checked-out sha (the shape of
``contracts/OMN-26709.yaml``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26316.yaml"
_ITEM_ID = "dod-omn26316-ac4-live-health-no-restore"
_WRAPPER = '"${OMNI_HOME:?}/omnibase_infra/scripts/onex"'


def _item() -> dict[str, Any]:
    document = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    (item,) = [i for i in document["dod_evidence"] if i["id"] == _ITEM_ID]
    return item


def _commands() -> list[str]:
    return [
        str(c["check_value"]) for c in _item()["checks"] if c["check_type"] == "command"
    ]


def test_item_is_local_done_gate_and_binds_no_hosted_ac() -> None:
    item = _item()
    assert item.get("execution_scope") == "local_done_gate"
    # A bound item must run on the hosted runner, which refuses a local_done_gate scope;
    # the AC4 binding lives on the hosted shape item below (the shape of OMN-26709).
    assert item.get("binds_ac") == []


def test_reads_go_through_lab_work_on_h201_at_head() -> None:
    commands = _commands()
    assert len(commands) == 2
    for command in commands:
        assert f"{_WRAPPER} lab-work run" in command
        assert "--bus-lane dev --host h201" in command
        assert "git rev-parse HEAD" in command
        assert not command.startswith(("docker ", "bash "))
        (window,) = re.findall(r"--window (\d+)", command)
        assert int(window) >= 15
        assert command.split(" -- ", 1)[1].split()[0] == "python3"


def test_reads_keep_their_predicates() -> None:
    health, restore = _commands()
    assert '"docker","inspect","omninode-runtime"' in health.replace(" ", "")
    assert "healthy 0 0" in health
    assert "{{.State.Health.FailingStreak}}" in health
    assert "{{.RestartCount}}" in health
    assert "/data/omninode/deploy-agent/state/jobs-dev" in restore
    assert "onex-boot-good" in restore
    assert "86400" in restore

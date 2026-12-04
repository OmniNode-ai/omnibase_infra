# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The OMN-25912 lab-work run items name the lab bus lane they publish on.

``onex lab-work run`` without ``--bus-lane`` publishes nowhere the lab serve
process listens, so the closer refuses the ticket on that alone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-25912.yaml"
_BUS_LANE_DEV = re.compile(r"\blab-work run\b[^\n]*?--bus-lane dev\b")


def names_dev_bus_lane(command: str) -> bool:
    return _BUS_LANE_DEV.search(" ".join(command.split())) is not None


def test_checker_rejects_a_command_without_the_flag() -> None:
    assert not names_dev_bus_lane("onex lab-work run --repo R --sha S -- true")
    assert names_dev_bus_lane("onex lab-work run --window 3 --bus-lane dev --repo R")


def test_lab_work_run_names_the_dev_bus_lane() -> None:
    doc = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    commands = [
        str(check["check_value"])
        for item in doc["dod_evidence"]
        for check in item.get("checks", [])
        if "lab-work run" in str(check.get("check_value", ""))
    ]
    assert commands, "OMN-25912 binds no lab-work run command"
    for command in commands:
        assert names_dev_bus_lane(command), command

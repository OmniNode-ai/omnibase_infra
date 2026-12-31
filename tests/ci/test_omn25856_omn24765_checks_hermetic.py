# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The OMN-24765 test checks clear the settings store kind (OMN-25856).

The runtime verifier's environment names a settings store kind that the verifier
tree cannot load, so one test failed there and passed in a bare shell.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-24765.yaml"
_CLEAR_STORE_KIND = re.compile(
    r"\benv\b[^|;&]*?-u ONEX_SETTINGS_STORE_KIND\b[^|;&]*?\buv run pytest\b"
)


def clears_store_kind(command: str) -> bool:
    return _CLEAR_STORE_KIND.search(" ".join(command.split())) is not None


def test_checker_rejects_a_command_without_the_flag() -> None:
    assert not clears_store_kind("env -u PYTHONPATH uv run pytest t")
    assert clears_store_kind(
        "env -u PYTHONPATH -u ONEX_SETTINGS_STORE_KIND uv run pytest t"
    )


def test_integration_checks_clear_the_settings_store_kind() -> None:
    doc = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    commands = [
        str(check["check_value"])
        for item in doc["dod_evidence"]
        for check in item.get("checks", [])
        if "uv run pytest tests/integration" in str(check.get("check_value", ""))
    ]
    assert commands, "OMN-24765 binds no uv run pytest tests/integration command"
    for command in commands:
        assert clears_store_kind(command), command

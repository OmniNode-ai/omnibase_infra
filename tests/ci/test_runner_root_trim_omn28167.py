# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The six-hourly root-disk TRIM of a write-heavy runner host (OMN-28167)."""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest

SYSTEMD = Path(__file__).resolve().parents[2] / "docker" / "runners" / "systemd"
pytestmark = pytest.mark.unit


def _unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string((SYSTEMD / name).read_text(encoding="utf-8"))
    return parser


def test_the_service_trims_the_root_file_system_only() -> None:
    service = _unit("onex-root-trim.service")["Service"]
    assert service["Type"] == "oneshot"
    assert service["ExecStart"] == "/usr/sbin/fstrim --verbose /"


def test_the_timer_fires_every_six_hours_without_catch_up() -> None:
    timer = _unit("onex-root-trim.timer")["Timer"]
    assert timer["OnCalendar"] == "*-*-* 05/6:00:00 UTC"
    assert timer["Unit"] == "onex-root-trim.service"
    assert "Persistent" not in timer

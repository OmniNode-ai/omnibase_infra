# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""AC1 (OMN-27548): the design names registration, route and the offline case."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_DESIGN = Path(__file__).resolve().parents[2] / "docs/design/connect_any_machine.txt"


def _text() -> str:
    return _DESIGN.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "heading", ["## Registration", "## Route", "## Offline failure"]
)
def test_design_has_section(heading: str) -> None:
    assert heading in _text()


def test_offline_case_names_its_failure_outcome() -> None:
    offline = _text().split("## Offline failure", 1)[1]
    assert "TARGET_UNAVAILABLE" in offline
    assert "DETACHED" in offline

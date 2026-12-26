# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""No writer may treat a broker position alone as a record's identity (OMN-19998).

An offset repeats when a broker loses its log. A writer that names the offset in
an ``ON CONFLICT`` target discards the new record without an error.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[3] / "src" / "omnibase_infra"
_POSITION_TARGET = re.compile(r"ON\s+CONFLICT\s*\([^)]*offset[^)]*\)", re.IGNORECASE)


def test_no_writer_names_an_offset_as_its_conflict_target() -> None:
    offenders = [
        f"{path.relative_to(_SRC)}: {match.group(0)}"
        for path in sorted(_SRC.rglob("*.py"))
        for match in _POSITION_TARGET.finditer(path.read_text(encoding="utf-8"))
    ]

    assert offenders == []


def test_the_pattern_sees_the_form_it_refuses() -> None:
    assert _POSITION_TARGET.search(
        "ON CONFLICT (topic, partition, kafka_offset) DO NOTHING"
    )

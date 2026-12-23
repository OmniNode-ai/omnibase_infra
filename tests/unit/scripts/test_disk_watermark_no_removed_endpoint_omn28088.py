# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The disk watermark script names no removed Docker projection endpoint (OMN-28088)."""

from __future__ import annotations

from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "disk-watermark-check.sh"


@pytest.mark.unit
def test_script_names_no_removed_docker_projection_endpoint() -> None:
    assert ":3002/api/events" not in SCRIPT.read_text(encoding="utf-8")

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The pool prover gives the slot build ONEX_PRODUCT_CLONE_ROOT (OMN-19998).

The dev-lane compose requires ONEX_PRODUCT_CLONE_ROOT, which only the deploy
agent sets. ``prepr_pool_prove.sh`` runs ``prepr_verify_lane.sh`` outside the
agent, so compose died at interpolation unless the prover passes the clone
root it already holds.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
PROVE = ROOT / "scripts/runtime_build/prepr_pool_prove.sh"


def test_slot_build_declares_product_clone_root() -> None:
    lines = [
        line
        for line in PROVE.read_text().splitlines()
        if "prepr_verify_lane.sh" in line and not line.lstrip().startswith("#")
    ]
    assert lines, "prepr_pool_prove.sh no longer runs prepr_verify_lane.sh"
    for line in lines:
        assert re.search(r'ONEX_PRODUCT_CLONE_ROOT="\$R"', line), line

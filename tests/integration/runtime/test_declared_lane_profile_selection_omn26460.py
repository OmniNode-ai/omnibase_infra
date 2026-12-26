# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26460: a profile's declaring file selects that profile's list at boot.

Reads the shipped declaration and each file its profiles name, then builds the
node selection a runtime builds from the lane that file sets.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from omnibase_infra.models.runtime.model_runtime_lane_node_exclusion import (
    ModelRuntimeLaneNodeExclusion,
    lane_profile,
)
from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ModelRuntimeNodeSelection,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACTS_DIR = REPO_ROOT / "contracts"
LANE_LINE = re.compile(
    r"""^\s*ONEX_RUNTIME_LANE:\s*["']?([a-z0-9-]+)["']?\s*(?:#.*)?$""", re.MULTILINE
)


def test_each_declaring_file_lane_selects_its_profile_exclusions() -> None:
    declaration = ModelRuntimeLaneNodeExclusion.load(
        ModelRuntimeLaneNodeExclusion.declaration_path(CONTRACTS_DIR)
    )
    checked = 0
    for profile, entry in declaration.profiles.items():
        for source in entry.declared_by:
            text = (REPO_ROOT / source).read_text(encoding="utf-8")
            lanes = {
                lane
                for lane in LANE_LINE.findall(text)
                if lane_profile(lane) == profile
            }
            assert lanes, f"{source} declares no lane of profile {profile}"
            for lane in lanes:
                selection = ModelRuntimeNodeSelection.from_env(
                    {
                        "ONEX_CONTRACTS_DIR": str(CONTRACTS_DIR),
                        "ONEX_RUNTIME_LANE": lane,
                    }
                )
                assert selection.declared_excluded == entry.excluded_contracts
                assert selection.declared_excluded
                assert not any(
                    selection.admits(name) for name in entry.excluded_contracts
                )
                checked += 1
    assert checked

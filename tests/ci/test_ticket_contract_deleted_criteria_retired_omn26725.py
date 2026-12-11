# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Contract OMN-26725 retires every binding of a criterion the ticket deleted (OMN-26725).

The ticket now carries AC1 to AC3; AC26725001 to AC26725005 were deleted. A
binding that still names one of them without a supersedes_ac_binding entry makes
the local Done gate read CRITERIA_DRIFT. The contract is read from the committed
tree (HEAD), so the check reads the revision under test and not an overlaid copy.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_PATH = "contracts/OMN-26725.yaml"
DELETED_PREFIX = "AC26725"


def _unretired_bindings(contract: dict[str, Any]) -> list[tuple[str, str]]:
    items = contract["dod_evidence"]
    retired = {
        (entry["item"], entry["label"])
        for item in items
        for entry in item.get("supersedes_ac_binding", [])
        if entry["item"] != item["id"]
    }
    return [
        (item["id"], label)
        for item in items
        for label in item.get("binds_ac", [])
        if label.startswith(DELETED_PREFIX) and (item["id"], label) not in retired
    ]


@pytest.mark.unit
def test_committed_contract_retires_deleted_criteria_bindings() -> None:
    committed = subprocess.run(
        ["git", "show", f"HEAD:{CONTRACT_PATH}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env=scrub_git_location_env(os.environ),
    ).stdout
    assert _unretired_bindings(yaml.safe_load(committed)) == []


@pytest.mark.unit
def test_unretired_binding_is_reported() -> None:
    contract = {
        "dod_evidence": [
            {"id": "item-a", "binds_ac": ["AC26725001", "AC1"]},
            {"id": "item-b", "binds_ac": ["AC26725002"]},
            {
                "id": "item-b",
                "supersedes_ac_binding": [{"item": "item-b", "label": "AC26725002"}],
            },
            {
                "id": "carrier",
                "supersedes_ac_binding": [{"item": "item-c", "label": "AC26725003"}],
            },
            {"id": "item-c", "binds_ac": ["AC26725003"]},
        ]
    }
    # item-b only carries its own retirement, which the verifier refuses.
    assert _unretired_bindings(contract) == [
        ("item-a", "AC26725001"),
        ("item-b", "AC26725002"),
    ]

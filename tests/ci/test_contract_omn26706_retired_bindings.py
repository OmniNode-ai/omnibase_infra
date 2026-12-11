# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26706: ``contracts/OMN-26706.yaml`` retires the three bindings the live ticket never carried.

The live ticket carries AC1 to AC8 only, so AC26706001, AC26706002 and AC26706003 were
never on it. The contract retires each binding with a typed ``supersedes_ac_binding``
entry. The read is of the contract as committed at ``HEAD``: the hosted control copies
the new contract over the older commit's tree, so a working-tree read could not tell
the two apart, while the committed read at the older commit has no retirement and the
test fails there.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = "contracts/OMN-26706.yaml"
_RETIRED = {"AC26706001", "AC26706002", "AC26706003"}


def _committed_contract() -> dict[str, Any]:
    """Return the contract as committed at HEAD, never the working tree."""
    text = subprocess.run(
        ["git", "show", f"HEAD:{_CONTRACT}"],
        cwd=_ROOT,
        env=scrub_git_location_env(os.environ),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return document


def test_the_three_unfiled_bindings_are_retired() -> None:
    retired = {
        entry["label"]: entry["reason_kind"]
        for item in _committed_contract()["dod_evidence"]
        for entry in item.get("supersedes_ac_binding") or []
    }
    assert set(retired) == _RETIRED, retired
    assert set(retired.values()) == {"no_longer_applicable"}, retired


def test_every_dod_item_is_still_present() -> None:
    ids = {item["id"] for item in _committed_contract()["dod_evidence"]}
    assert ids == {
        "dod-omn26706-newest-copy-judged",
        "dod-omn26706-fetch-names-workflow",
        "dod-omn26706-core-pin-lane-work-models",
        "dod-omn26706-retired-bindings-parse",
    }, ids

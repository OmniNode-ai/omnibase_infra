# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-15796: ``contracts/OMN-15796.yaml`` no longer declares the deleted AC15796001.

The live ticket carries no criterion labelled AC15796001, so a contract that declares it
as an acceptance criterion drifts from the ticket. The contract declares no invented
criterion and retires the old binding with a ``supersedes_ac_binding`` entry on an item
that does not bind the deleted label. The read is of the contract as committed at ``HEAD``.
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
_CONTRACT = "contracts/OMN-15796.yaml"
_DELETED = "AC15796001"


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


def test_contract_declares_no_criterion_the_ticket_lacks() -> None:
    declared = {
        a["id"] for r in _committed_contract()["requirements"] for a in r["acceptance"]
    }
    assert _DELETED not in declared, declared


def test_deleted_criterion_binding_is_retired_by_an_item_that_binds_no_criterion() -> (
    None
):
    retired: set[tuple[str, str]] = set()
    for item in _committed_contract()["dod_evidence"]:
        for entry in item.get("supersedes_ac_binding") or []:
            assert _DELETED not in (item.get("binds_ac") or []), item["id"]
            retired.add((entry["label"], entry["item"]))
    claimants = {
        (_DELETED, i["id"])
        for i in _committed_contract()["dod_evidence"]
        if _DELETED in (i.get("binds_ac") or [])
    }
    assert retired == claimants, (retired, claimants)
    assert retired, "no retirement recorded"


def test_retired_item_exists() -> None:
    ids = {i["id"] for i in _committed_contract()["dod_evidence"]}
    assert "dod-omn15796-no-bundled-npm" in ids

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27110: ``contracts/OMN-27110.yaml`` delivers all three ticket criteria.

The behaviour of AC1, AC2 and AC3 is on ``dev``, but the contract named only AC3 in
``delivers`` and pinned no criterion by hash. The read is of the contract as committed
at ``HEAD``: the hosted control copies the new contract over the merge base's tree, so
a working-tree read could not tell the two apart.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_CONTRACT = "contracts/OMN-27110.yaml"
_CRITERIA = {"AC1", "AC2", "AC3"}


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


def test_contract_delivers_every_criterion_of_the_ticket() -> None:
    assert set(_committed_contract()["delivers"]) == _CRITERIA


def test_every_delivered_criterion_is_pinned_and_bound_to_a_hosted_check() -> None:
    contract = _committed_contract()
    statements = {
        a["id"]: a["statement"]
        for r in contract["requirements"]
        for a in r["acceptance"]
    }
    pins = {
        b["label"]: b["criterion_hash"]
        for item in contract["dod_evidence"]
        for b in item.get("ac_bindings") or []
    }
    bound = {
        label
        for item in contract["dod_evidence"]
        if item.get("checks") and item.get("execution_scope") != "local_done_gate"
        for label in item.get("binds_ac") or []
    }
    assert bound == _CRITERIA
    assert pins == {
        label: hashlib.sha256(statements[label].encode("utf-8")).hexdigest()
        for label in _CRITERIA
    }

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24009: the AC1 binding provenance matches the contract's AC1 criterion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-24009.yaml"
_ITEM_ID = "dod-omn24009-ac1-accepted-20261202t0745z"


def _load() -> dict[str, Any]:
    loaded = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_ac1_provenance_hash_matches_criterion_statement() -> None:
    contract = _load()
    records = contract["context"]["ac_binding_provenance"][_ITEM_ID]
    assert [r["label"] for r in records] == ["AC1"]
    statement = next(
        ac["statement"]
        for req in contract["requirements"]
        for ac in req["acceptance"]
        if ac["id"] == "AC1"
    )
    digest = hashlib.sha256(statement.strip().encode("utf-8")).hexdigest()
    assert records[0]["criterion_hash"] == digest


def test_ac1_accepted_item_binds_ac1_with_a_test_check() -> None:
    contract = _load()
    items = [i for i in contract["dod_evidence"] if i["id"] == _ITEM_ID]
    assert len(items) == 1
    assert items[0]["binds_ac"] == ["AC1"]
    assert {c["check_type"] for c in items[0]["checks"]} == {"test_passes"}

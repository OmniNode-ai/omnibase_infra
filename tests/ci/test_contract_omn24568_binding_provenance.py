# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24568: accepted AC bindings carry the criterion hash on an item of their own."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-24568.yaml"
_ITEM_ID = "dod-omn24568-accepted-20261205t2345z"
_ACCEPTED = ["AC1", "AC2", "AC4"]


def _load() -> dict[str, Any]:
    loaded = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_provenance_hashes_match_criterion_statements() -> None:
    contract = _load()
    records = contract["context"]["ac_binding_provenance"][_ITEM_ID]
    assert [r["label"] for r in records] == _ACCEPTED
    statements = {
        ac["id"]: ac["statement"]
        for req in contract["requirements"]
        for ac in req["acceptance"]
    }
    for record in records:
        digest = hashlib.sha256(
            statements[record["label"]].strip().encode("utf-8")
        ).hexdigest()
        assert record["criterion_hash"] == digest


def test_accepted_item_is_new_and_binds_only_accepted_criteria_with_test_checks() -> (
    None
):
    contract = _load()
    items = [i for i in contract["dod_evidence"] if i["id"] == _ITEM_ID]
    assert len(items) == 1
    assert items[0]["binds_ac"] == _ACCEPTED
    assert {c["check_type"] for c in items[0]["checks"]} == {"test_passes"}

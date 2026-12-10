# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-22617: each accepted binding record carries the hash of its criterion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-22617.yaml"
_ITEMS = {
    "dod-omn22617-ac1-accepted-20261125t1145z": "AC1",
    "dod-omn22617-ac2-accepted-20261125t1145z": "AC2",
}


def _load() -> dict[str, Any]:
    loaded = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_provenance_hashes_match_criterion_statements() -> None:
    contract = _load()
    statements = {
        ac["id"]: ac["statement"]
        for req in contract["requirements"]
        for ac in req["acceptance"]
    }
    provenance = contract["context"]["ac_binding_provenance"]
    assert set(provenance) == set(_ITEMS)
    for item_id, label in _ITEMS.items():
        records = provenance[item_id]
        assert [r["label"] for r in records] == [label]
        digest = hashlib.sha256(statements[label].strip().encode("utf-8")).hexdigest()
        assert records[0]["criterion_hash"] == digest


def test_accepted_items_bind_their_criterion() -> None:
    contract = _load()
    for item_id, label in _ITEMS.items():
        items = [i for i in contract["dod_evidence"] if i["id"] == item_id]
        assert len(items) == 1
        assert items[0]["binds_ac"] == [label]

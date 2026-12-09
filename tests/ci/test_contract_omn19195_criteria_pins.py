# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19195: the contract pins the live criteria AC1 to AC4 and retires the deleted AC5."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-19195.yaml"
# sha256 of each live criterion line (whitespace collapsed) as read from the
# ticket on 2026-12-06T15:32:00Z.
_LIVE_HASHES = {
    "AC1": "7ee4ea822ad1d458d28c99ecea1069b8d07f618264ab2db3f3cdee62e91d42e8",
    "AC2": "abaa1272f35946dd6d4bde6add2b26d08bfb7d2bfd8331bb3881ba4fb669657b",
    "AC3": "f9d39fc17e7c9937a5fa3af978878e9352c9f6ccfb22ec083c8ca21b88498d4d",
    "AC4": "a7cc3ed3dc1d198217364370d8ac9904b841b65f8008e5f9cd992d2fcf5539e1",
}
_DELETED = {"AC5"}


def _hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def _contract() -> dict[str, Any]:
    loaded = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def test_declared_statements_hash_to_the_live_criteria() -> None:
    for req in _contract()["requirements"]:
        for ac in req["acceptance"]:
            assert _hash(ac["statement"]) == _LIVE_HASHES[ac["id"]], ac["id"]


def test_every_live_label_has_one_accepted_pin_equal_to_the_live_hash() -> None:
    records = [
        rec
        for item in _contract()["dod_evidence"]
        for rec in item.get("ac_bindings") or []
    ]
    assert sorted(r["label"] for r in records) == sorted(_LIVE_HASHES)
    for rec in records:
        assert rec["criterion_hash"] == _LIVE_HASHES[rec["label"]], rec["label"]
        assert rec["accepted_by"] and rec["accepted_at"], rec["label"]


def test_deleted_label_is_retired_and_no_item_binds_it() -> None:
    contract = _contract()
    retired = {
        entry["label"]
        for item in contract["dod_evidence"]
        for entry in item.get("supersedes_ac_binding") or []
    }
    assert retired == _DELETED
    for item in contract["dod_evidence"]:
        assert set(item.get("binds_ac") or []) <= set(_LIVE_HASHES), item["id"]


def test_pin_check_detects_a_changed_criterion() -> None:
    """Known bad: an edited AC2 line no longer hashes to the pinned value."""
    assert _hash("AC2 — something else") != _LIVE_HASHES["AC2"]

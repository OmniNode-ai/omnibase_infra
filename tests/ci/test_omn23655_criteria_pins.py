# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-23655 pins live criteria AC1 to AC4 by hash."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-23655.yaml"
# sha256 of each live criterion line (whitespace collapsed) as read from the
# ticket on 2026-12-06T03:13:26Z.
LIVE_HASHES = {
    "AC1": "7f0d51eef68400d5d781efdf3cadb08a9d2c02f31be0538e4897b0be4511d15b",
    "AC2": "6a5728c8e341ab85a151afa22ee3d0e3f00348819110b4e50cecd2f63316a538",
    "AC3": "40cbbc98dde67f146e93c6b8ccb14f253545dbd6b07a78273f4b3e4a5d9952e7",
    "AC4": "179e91353d1a971bde86716a1726bc12c56a48483b485494f382e562b6c07651",
}


def _hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def _contract() -> dict:
    return yaml.safe_load(CONTRACT.read_text())


def test_every_live_label_has_a_pin_equal_to_the_live_hash() -> None:
    pins = {
        rec["label"]: rec
        for item in _contract()["dod_evidence"]
        for rec in item.get("ac_bindings", [])
    }
    assert {k: v["criterion_hash"] for k, v in pins.items()} == LIVE_HASHES


def test_the_pins_item_declares_no_binds_ac() -> None:
    """The repo's binding gate rejects ac_bindings beside binds_ac (OMN-20073)."""
    pins = [i for i in _contract()["dod_evidence"] if "ac_bindings" in i]
    assert [i["id"] for i in pins] == ["dod-omn23655-criteria-pins"]
    assert "binds_ac" not in pins[0]


def test_no_item_binds_a_label_this_change_does_not_deliver() -> None:
    for item in _contract()["dod_evidence"]:
        assert item.get("binds_ac", []) == [], item["id"]


def test_ac5_is_not_declared_and_nothing_retires_it() -> None:
    """AC5 was never merged on dev, so no item may supersede a label it never bound."""
    contract = _contract()
    declared = [
        a["id"] for r in contract["requirements"] for a in r.get("acceptance", [])
    ]
    assert declared == []
    assert not [
        item["id"]
        for item in contract["dod_evidence"]
        if "supersedes_ac_binding" in item
    ]


def test_pin_test_detects_a_changed_criterion() -> None:
    """Known bad: an edited AC2 line no longer hashes to the pinned value."""
    assert _hash("AC2: something else") != LIVE_HASHES["AC2"]

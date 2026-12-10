# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-26715 pins live criteria AC1 to AC3 by hash and declares AC3."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26715.yaml"
# sha256 of each live criterion line (whitespace collapsed) as read from the
# ticket on 2026-12-06T18:32:10Z.
LIVE_HASHES = {
    "AC1": "f0ce25e24d8a6528c0c3c63b1eed3230305c56b29ef6fcbe9b4066fce0a02ca1",
    "AC2": "d88452cace5d5a181143e5b406b81333696f4b2d547ae6e411b57e7a6f0f08a8",
    "AC3": "a17a75e9c26853810317d528f2f3cdce671f1d34f2b08100e573464214f79062",
}


def _hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def _contract() -> dict:
    return yaml.safe_load(CONTRACT.read_text())


def test_declared_statements_hash_to_the_live_criteria() -> None:
    declared = {
        a["id"]: _hash(a["statement"])
        for r in _contract()["requirements"]
        for a in r["acceptance"]
    }
    assert declared == {"AC3": LIVE_HASHES["AC3"]}


def test_every_label_has_an_accepted_pin_equal_to_the_live_hash() -> None:
    pins = {
        rec["label"]: rec
        for item in _contract()["dod_evidence"]
        for rec in item.get("ac_bindings", [])
    }
    assert set(pins) == set(LIVE_HASHES)
    for label, rec in pins.items():
        assert rec["criterion_hash"] == LIVE_HASHES[label], label
        assert rec["accepted_by"] and rec["accepted_at"], label


def test_bound_labels_are_live_labels() -> None:
    for item in _contract()["dod_evidence"]:
        assert set(item.get("binds_ac", [])) <= set(LIVE_HASHES), item["id"]


def test_pin_test_detects_a_changed_criterion() -> None:
    """Known bad: an edited AC1 line no longer hashes to the pinned value."""
    assert _hash("AC1: something else") != LIVE_HASHES["AC1"]

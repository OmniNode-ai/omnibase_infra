# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-26963 declares live criterion AC1 and pins AC1 to AC3 by hash."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26963.yaml"
# sha256 of each live criterion line (whitespace collapsed) as read from the
# ticket on 2026-12-05T21:57:44Z.
LIVE_HASHES = {
    "AC1": "168072c1bf1870e4eab80016bf299e8a8b579606ffbecd017fbd649f85e9bccb",
    "AC2": "9d627582ff2894adbbf577039b7fffb219a551aeedbe17ff591684c769cbf192",
    "AC3": "244f630987f7339212ae602b2b152d6dc26524388ea46912d3fce44c85b219f0",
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
    assert declared == {"AC1": LIVE_HASHES["AC1"]}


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
    """Known bad: an edited AC2 line no longer hashes to the pinned value."""
    assert _hash("AC2: something else") != LIVE_HASHES["AC2"]

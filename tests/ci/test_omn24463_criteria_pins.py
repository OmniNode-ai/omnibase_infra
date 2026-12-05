# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-24463 declares the live criteria and pins them by hash."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-24463.yaml"
# sha256 of each live criterion line (whitespace collapsed) as read from the
# ticket on 2026-12-04T19:26:07Z; the consumer's own hash, not a local one.
LIVE_HASHES = {
    "AC1": "eca7b9000a8063fdf12923e90aafbf2349fd82de291bb60d301bc0ab32375072",
    "AC2": "52d2319528b82e23890e1d3657e7a282127e01aaaade6bfd8cd47467b3b1f2b2",
    "AC3": "174757234ff74b31a5aee61c279236a4455d75a2a592fe5761f37dc6bd3e25c4",
    "AC4": "ca2270c45f542832064580b29946a46c6bab5bc8906b0bc65d15c616b6a000c6",
    "AC5": "25c58ccf765b053ae58da61e3726bae31d4f9208ca869b2dae3e01bdea970d92",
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
    assert declared == LIVE_HASHES


def test_every_accepted_pin_equals_the_live_hash() -> None:
    records = [
        (item_id, rec)
        for item_id, recs in _contract()["context"]["accepted_ac_bindings"].items()
        for rec in recs
    ]
    assert records, "no accepted_ac_bindings record found"
    for item_id, rec in records:
        assert rec["criterion_hash"] == LIVE_HASHES[rec["label"]], item_id
        assert rec["accepted_by"] and rec["accepted_at"], item_id


def test_bound_labels_are_live_labels() -> None:
    for item in _contract()["dod_evidence"]:
        assert set(item.get("binds_ac", [])) <= set(LIVE_HASHES), item["id"]


def test_pin_test_detects_a_changed_criterion() -> None:
    """Known bad: an edited AC3 line no longer hashes to the pinned value."""
    assert _hash("AC3: something else") != LIVE_HASHES["AC3"]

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
    """Known bad: an edited AC1 line no longer hashes to the pinned value."""
    assert _hash("AC1: something else") != LIVE_HASHES["AC1"]


def test_cut_lab_ref_exports_the_expected_build_source() -> None:
    """The delivered change: the script exports EXPECTED_BUILD_SOURCE with BUILD_SOURCE."""
    script = CONTRACT.parents[1] / "scripts" / "runtime_build" / "cut-lab-ref.sh"
    assert 'export BUILD_SOURCE="workspace" EXPECTED_BUILD_SOURCE="workspace"' in (
        script.read_text()
    )

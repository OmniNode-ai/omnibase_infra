# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-26121 retires every binding of a criterion the ticket no longer carries."""

from __future__ import annotations

from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-26121.yaml"
LIVE_LABELS = {"AC1", "AC2", "AC3"}


def _unretired(contract: dict) -> list[tuple[str, str]]:
    items = contract["dod_evidence"]
    retired = {
        (entry["item"], entry["label"])
        for item in items
        for entry in item.get("supersedes_ac_binding", [])
    }
    return [
        (item["id"], label)
        for item in items
        for label in item.get("binds_ac", [])
        if label not in LIVE_LABELS and (item["id"], label) not in retired
    ]


def test_every_binding_of_a_gone_criterion_is_retired() -> None:
    assert _unretired(yaml.safe_load(CONTRACT.read_text())) == []


def test_a_binding_to_a_gone_criterion_without_an_entry_is_found() -> None:
    planted = {"dod_evidence": [{"id": "x", "binds_ac": ["AC9"]}]}
    assert _unretired(planted) == [("x", "AC9")]


def test_every_entry_names_a_gone_criterion_and_a_carried_item() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    ids = {item["id"] for item in contract["dod_evidence"]}
    entries = [
        e for i in contract["dod_evidence"] for e in i.get("supersedes_ac_binding", [])
    ]
    assert entries
    for entry in entries:
        assert entry["label"] not in LIVE_LABELS, entry
        assert entry["item"] in ids, entry

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: no acceptance criterion is declared under a label the contract retired.

``contracts/OMN-19998.yaml`` declared AC4 to AC48 that the live ticket never carried, so
``node_dod_criteria_check_effect`` held every pull request citing the ticket with
CRITERIA_DRIFT. The contract retires those labels through typed ``supersedes_ac_binding``
entries and keeps their checks running under one carrier item. This pins that state: a retired
label that comes back as an acceptance criterion, or a new criterion the ticket does not carry,
fails here instead of at the drift check on the next pull request.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-19998.yaml"
# The criteria the contract has always declared. A floor, not the whole set: a pull request
# that adds a criterion must not have to edit this file in lockstep, because two concurrent
# pull requests then break each other in the merge queue (AC55/AC56, 2026-12-01).
FLOOR = {"AC1", "AC2", "AC3", "AC49", "AC50", "AC51", "AC52", "AC53", "AC54", "AC55"}
RETIRED = {
    "AC4",
    "AC5",
    "AC6",
    "AC7",
    "AC8",
    "AC9",
    "AC10",
    "AC11",
    "AC12",
    "AC13",
    "AC14",
    "AC15",
    "AC16",
    "AC17",
    "AC20",
    "AC21",
    "AC22",
    "AC23",
    "AC24",
    "AC25",
    "AC26",
    "AC27",
    "AC28",
    "AC29",
    "AC30",
    "AC31",
    "AC32",
    "AC33",
    "AC34",
    "AC35",
    "AC36",
    "AC37",
    "AC38",
    "AC39",
    "AC40",
    "AC41",
    "AC42",
    "AC43",
    "AC45",
    "AC46",
    "AC47",
    "AC48",
}


def retired_labels(contract: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    for item in contract.get("dod_evidence", []):
        for entry in item.get("supersedes_ac_binding", []):
            if entry.get("reason_kind") == "no_longer_applicable":
                labels.add(str(entry["label"]).upper())
    return labels


def declared_labels(contract: dict[str, Any]) -> set[str]:
    return {
        str(criterion["id"]).upper()
        for requirement in contract.get("requirements", [])
        for criterion in requirement.get("acceptance", [])
    }


def bound_labels(contract: dict[str, Any]) -> set[str]:
    """Labels some evidence item binds, less the labels the contract retired."""
    labels = {
        str(label).upper()
        for item in contract.get("dod_evidence", [])
        for label in (item.get("binds_ac") or [])
    }
    return labels - retired_labels(contract)


def test_the_contract_retires_the_contract_only_labels_and_still_declares_ac1_to_ac3_and_ac49_to_ac55() -> (
    None
):
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    assert retired_labels(contract) >= RETIRED
    declared = declared_labels(contract)
    assert declared >= FLOOR
    assert not declared & retired_labels(contract)


def test_every_declared_criterion_is_bound_and_every_bound_label_is_declared() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    assert declared_labels(contract) == bound_labels(contract)


def test_every_retired_label_names_the_item_that_bound_it() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in contract["dod_evidence"]}
    for item in contract["dod_evidence"]:
        for entry in item.get("supersedes_ac_binding", []):
            assert entry["item"] in items, entry["item"]
            assert entry["label"] in (items[entry["item"]].get("binds_ac") or []), entry


def test_control_a_contract_declaring_a_retired_label_is_caught() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    contract["requirements"][0]["acceptance"].append(
        {"id": "AC4", "statement": "AC4: back again -- falsifier: none"}
    )
    assert declared_labels(contract) & retired_labels(contract) == {"AC4"}


def test_control_a_criterion_no_evidence_binds_is_caught() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    contract["requirements"][0]["acceptance"].append(
        {"id": "AC9999", "statement": "AC9999: nothing binds this -- falsifier: none"}
    )
    assert declared_labels(contract) - bound_labels(contract) == {"AC9999"}


def test_control_an_evidence_label_no_requirement_declares_is_caught() -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    contract["dod_evidence"][0].setdefault("binds_ac", []).append("AC9998")
    assert bound_labels(contract) - declared_labels(contract) == {"AC9998"}

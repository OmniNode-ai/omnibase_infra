# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The contract of OMN-27017 pins the live criteria AC1 and AC2 and retires AC3."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-27017.yaml"
# sha256 of each live criterion line of OMN-27017 (whitespace collapsed) as read
# from the ticket on 2026-12-07T19:38:08Z; the consumer's own hash, not a local one.
LIVE_HASHES = {
    "AC1": "d8e8a92bfd7321e7d3b0f2cb9aa5aae897f58c1ef179b0e3deae2fb680aa790d",
    "AC2": "340097d30bfae6d0ccac86954aaa51dcada146e84a69c07023a07a32f702617b",
}


def _hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def _provenance() -> dict:
    return yaml.safe_load(CONTRACT.read_text())["context"]["ac_binding_provenance"]


def _item(item_id: str) -> dict:
    items = yaml.safe_load(CONTRACT.read_text())["dod_evidence"]
    return next(i for i in items if i["id"] == item_id)


def test_pins_equal_the_live_hashes_and_are_accepted() -> None:
    records = _provenance()["dod-omn27017-criteria-rebind"]
    assert {r["label"] for r in records} == set(LIVE_HASHES)
    for rec in records:
        assert rec["criterion_hash"] == LIVE_HASHES[rec["label"]]
        assert rec["accepted_by"]
        assert rec["accepted_at"]


def test_no_item_carries_ac_bindings() -> None:
    """The repo contract rule is binds_ac on the item and provenance in context."""
    items = yaml.safe_load(CONTRACT.read_text())["dod_evidence"]
    assert not [i["id"] for i in items if "ac_bindings" in i]


def test_deleted_ac3_is_retired_from_its_item() -> None:
    retirements = _item("dod-omn27017-criteria-rebind")["supersedes_ac_binding"]
    assert [(r["item"], r["label"]) for r in retirements] == [
        ("dod-omn27017-broker-ready-before-exec", "AC3")
    ]
    assert retirements[0]["retired_by"] and retirements[0]["retired_at"]


def test_pin_test_detects_a_changed_criterion() -> None:
    """Known bad: an edited AC1 line no longer hashes to the pinned value."""
    pinned = _provenance()["dod-omn27017-criteria-rebind"][0]["criterion_hash"]
    assert _hash("AC1: something else") != pinned


def test_the_pinned_change_waits_for_the_broker_before_exec() -> None:
    """The change these pins ride on: the sizing step waits, then execs into redpanda."""
    workflow = (
        CONTRACT.parents[1]
        / ".github"
        / "workflows"
        / "deliver-dev-candidate-to-staging.yml"
    ).read_text()
    wait = workflow.index('kubectl rollout status "${BROKER}"')
    first_exec = workflow.index('kubectl exec -n "${LAB_NAMESPACE}" "${BROKER}"')
    assert wait < first_exec
    assert '"${BROKER}" -c redpanda --' in workflow

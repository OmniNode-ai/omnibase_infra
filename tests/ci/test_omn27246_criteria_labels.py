# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27246 labels each live criterion once: the delivered pair is AC4 and AC5.

The ticket's own acceptance block carries AC1 to AC3 (the runner design that was
abandoned, and the cloud-dev readback). The criteria note beneath it restates the
delivered fence-and-successor pair. Under the labels AC1 and AC2 that pair made two live
criteria per label, which the drift reader refuses as ``duplicate_label``.
"""

from __future__ import annotations

from pathlib import Path

import yaml

CONTRACT = Path(__file__).resolve().parents[2] / "contracts" / "OMN-27246.yaml"
TICKET_BLOCK_LABELS = {"AC1", "AC2", "AC3"}
DELIVERED = {"AC4", "AC5"}


def _contract() -> dict:
    return yaml.safe_load(CONTRACT.read_text())


def _declared() -> list[str]:
    return [a["id"] for r in _contract()["requirements"] for a in r["acceptance"]]


def test_declared_labels_do_not_reuse_the_ticket_block_labels() -> None:
    assert not set(_declared()) & TICKET_BLOCK_LABELS


def test_declared_labels_are_the_delivered_pair_each_once() -> None:
    assert sorted(_declared()) == sorted(DELIVERED)


def test_delivers_and_bindings_name_only_declared_labels() -> None:
    contract = _contract()
    assert set(contract["delivers"]) == DELIVERED
    for item in contract["dod_evidence"]:
        assert set(item["binds_ac"]) <= DELIVERED, item["id"]


def test_each_statement_opens_with_its_own_label() -> None:
    for r in _contract()["requirements"]:
        for a in r["acceptance"]:
            assert a["statement"].startswith(f"{a['id']}: "), a["id"]


def test_check_detects_a_reused_label() -> None:
    """Known bad: the colliding pair AC1, AC2 intersects the ticket block labels."""
    assert {"AC1", "AC2"} & TICKET_BLOCK_LABELS

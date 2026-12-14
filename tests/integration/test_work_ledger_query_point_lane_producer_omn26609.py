# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Every topic the ledger client can publish to is declared and granted on disk (OMN-26609).

Reads the real client contract, the real principal bindings and the real derived grants from
the repository tree (no stand-ins) and holds the three to one another: a topic the client
picks for a query kind must be in the contract's ``publish_topics`` and must carry the same
produce grants as the window topic, or the broker refuses the first point query a lab host sends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.handler_work_ledger_query import (
    load_work_ledger_query_client_config,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "src/omnibase_infra/contracts/work_ledger_query_client.contract.yaml"
BINDINGS = ROOT / "deploy/lab/developer-principal-bindings.yaml"
DERIVED = ROOT / "deploy/lab/developer-principal-derived-grants.json"
POINT_KINDS = ("holds", "open-claims", "inbox", "open-rulings")
WINDOW_KINDS = ("rows", "newest-per-lane", "rulings")


def _picked_topics() -> dict[str, str]:
    config = load_work_ledger_query_client_config()
    return {
        kind: config.command_topic_for(kind) for kind in (*POINT_KINDS, *WINDOW_KINDS)
    }


def test_every_picked_topic_is_declared_in_the_contract_publish_topics() -> None:
    declared = set(yaml.safe_load(CONTRACT.read_text())["event_bus"]["publish_topics"])
    picked = _picked_topics()
    assert len(set(picked.values())) == 2, "positive control: two lanes, two topics"
    assert set(picked.values()) <= declared


def test_every_picked_topic_has_a_produce_binding_and_a_derived_write_grant() -> None:
    bindings = yaml.safe_load(BINDINGS.read_text())["bindings"]
    produced = {b["physical_topic"] for b in bindings if b["direction"] == "produce"}
    grants = json.loads(DERIVED.read_text())["grants"]
    written = {g["resource"] for g in grants if g["operation"] == "WRITE"}
    for topic in set(_picked_topics().values()):
        assert topic in produced
        assert topic in written


def test_a_point_kind_and_a_window_kind_do_not_share_a_topic() -> None:
    picked = _picked_topics()
    assert {picked[k] for k in POINT_KINDS}.isdisjoint(
        {picked[k] for k in WINDOW_KINDS}
    )

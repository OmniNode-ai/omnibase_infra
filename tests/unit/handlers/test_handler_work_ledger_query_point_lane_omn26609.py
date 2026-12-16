# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A point query goes to the point lane; every other kind to the window lane (OMN-26609).

The omnimarket node serves point kinds (holds, open-claims, inbox, open-rulings) from
``point_command_topic`` and the rest from the window topic. The client published every
kind to the window topic, so the push guard's one-page lookup queued behind window
reads and exceeded the reader bound (guard exit 69). The client contract now declares
the point topic, and the principal bindings grant produce on it to every principal that
holds the window-topic produce grant.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.handler_work_ledger_query import (
    HandlerWorkLedgerQuery,
    load_work_ledger_query_client_config,
)
from tests.unit.cli import test_work_ledger_query_client_omn20740 as client_tests

pytestmark = pytest.mark.unit

wire = client_tests.wire

ROOT = Path(__file__).resolve().parents[3]
BINDINGS = ROOT / "deploy/lab/developer-principal-bindings.yaml"
DERIVED = ROOT / "deploy/lab/developer-principal-derived-grants.json"
WINDOW = "onex.cmd.omnimarket.work-ledger-query-requested.v1"
POINT = "onex.cmd.omnimarket.work-ledger-point-query-requested.v1"

POINT_ANSWER = {
    "status": "ok",
    "watermark": "2026-12-13T00:00:00Z",
    "page_size": 500,
    "freshness": None,
    "parity": None,
}


def _client() -> HandlerWorkLedgerQuery:
    return HandlerWorkLedgerQuery(
        ModelKafkaEventBusConfig(bootstrap_servers="broker.invalid:9092")
    )


def test_the_client_contract_declares_the_point_topic() -> None:
    config = load_work_ledger_query_client_config()
    assert config.point_command_topic == POINT
    assert config.command_topic == WINDOW
    raw = yaml.safe_load(
        (
            ROOT / "src/omnibase_infra/contracts/work_ledger_query_client.contract.yaml"
        ).read_text()
    )
    assert POINT in raw["event_bus"]["publish_topics"]


@pytest.mark.parametrize("kind", ["open-rulings", "open-claims", "holds", "inbox"])
async def test_a_point_kind_is_published_to_the_point_topic(
    wire: SimpleNamespace, kind: str
) -> None:
    wire.reply_override = {**POINT_ANSWER, "query": kind}
    await _client().query({"query": kind, "ticket": "OMN-1"})
    assert wire.sent[0][0] == POINT


@pytest.mark.parametrize("kind", ["rows", "newest-per-lane", "rulings"])
async def test_a_window_kind_is_published_to_the_window_topic(
    wire: SimpleNamespace, kind: str
) -> None:
    await _client().query({"query": kind})
    assert wire.sent[0][0] == WINDOW


def _produce_principals() -> dict[str, set[str]]:
    bindings = yaml.safe_load(BINDINGS.read_text())["bindings"]
    produced: dict[str, set[str]] = {}
    for binding in bindings:
        if binding["direction"] == "produce":
            produced.setdefault(binding["broker"], set()).add(binding["physical_topic"])
    return produced


def test_every_broker_that_may_produce_the_window_topic_may_produce_the_point_topic() -> (
    None
):
    produced = _produce_principals()
    holders = {b for b, topics in produced.items() if WINDOW in topics}
    assert holders, "positive control: some broker holds the window produce grant"
    assert all(POINT in produced[b] for b in holders)


def test_the_derived_grants_hold_the_same_write_set_on_both_topics() -> None:
    grants = json.loads(DERIVED.read_text())["grants"]

    def ops(resource: str) -> set[tuple[str, str]]:
        return {
            (g["broker"], g["operation"])
            for g in grants
            if g["resource"] == resource and g["operation"] in ("WRITE", "DESCRIBE")
        }

    assert ops(WINDOW), "positive control: the window topic carries grants"
    assert ops(POINT) == ops(WINDOW)

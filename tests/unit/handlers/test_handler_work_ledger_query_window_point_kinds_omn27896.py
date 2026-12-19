# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The window digest and the repo rows go to the point lane (OMN-27896).

catchup.sh's 24 hour window and pause_check.sh's repo read waited 8 to 20 s in the window lane behind paged
reads of up to a week, while the store answers them in about 1.3 s. The omnimarket query node answers both
kinds (window-digest, repo-rows) on its point lane; the client accepts them and publishes them there, with
the repo the request names.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.handler_work_ledger_query import (
    HandlerWorkLedgerQuery,
    load_work_ledger_query_client_config,
)
from tests.unit.cli import test_work_ledger_query_client_omn20740 as client_tests

pytestmark = pytest.mark.unit

wire = client_tests.wire

POINT = "onex.cmd.omnimarket.work-ledger-point-query-requested.v1"
KINDS = ("window-digest", "repo-rows")


def test_the_client_declares_both_kinds_as_point_queries() -> None:
    config = load_work_ledger_query_client_config()
    for kind in KINDS:
        assert kind in config.queries
        assert kind in config.point_queries


@pytest.mark.parametrize("kind", KINDS)
async def test_a_window_point_kind_is_published_to_the_point_topic(
    wire: SimpleNamespace, kind: str
) -> None:
    wire.reply_override = {
        "status": "ok",
        "query": kind,
        "lines": [],
        "watermark": "2026-12-19T00:00:00Z",
        "page_size": 500,
        "freshness": None,
        "parity": None,
    }
    client = HandlerWorkLedgerQuery(
        ModelKafkaEventBusConfig(bootstrap_servers="broker.invalid:9092")
    )
    await client.query(
        {"query": kind, "since": "2026-12-19T00:00:00Z", "repo": "omnimarket"}
    )
    assert wire.sent[0][0] == POINT
    assert wire.sent[0][1]["payload"]["repo"] == "omnimarket"

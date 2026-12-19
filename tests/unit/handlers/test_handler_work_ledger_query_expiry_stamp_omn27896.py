# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ledger query client stamps the request so the node can drop it once its caller left (OMN-27896).

The omnimarket query node ages a request by ``requested_at`` against ``max_age_seconds`` and sends
no answer for an expired one (OMN-26433). The client sent neither, so every request whose caller
had already timed out was still worked: on 2026-12-19 the query-requested group stood about 100
requests behind a 27 a minute arrival rate and one rows read from the Mac answered after 233 s.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.handler_work_ledger_query import HandlerWorkLedgerQuery
from tests.unit.cli import test_work_ledger_query_client_omn20740 as client_tests

pytestmark = pytest.mark.unit

wire = client_tests.wire


def _client() -> HandlerWorkLedgerQuery:
    return HandlerWorkLedgerQuery(
        ModelKafkaEventBusConfig(bootstrap_servers="broker.invalid:9092")
    )


async def test_a_request_carries_its_send_time_and_its_callers_bound(
    wire: SimpleNamespace,
) -> None:
    before = datetime.now(UTC)
    await _client().query({"query": "rows"}, timeout_s=42.0)
    payload = wire.sent[0][1]["payload"]
    stamped = datetime.fromisoformat(payload["requested_at"].replace("Z", "+00:00"))
    assert stamped.tzinfo is not None
    assert before - timedelta(seconds=1) <= stamped <= datetime.now(UTC)
    assert payload["max_age_seconds"] == 42.0


async def test_a_callers_own_stamps_are_kept(wire: SimpleNamespace) -> None:
    await _client().query(
        {
            "query": "rows",
            "requested_at": "2026-12-19T00:00:00Z",
            "max_age_seconds": 5,
        },
        timeout_s=42.0,
    )
    payload = wire.sent[0][1]["payload"]
    assert payload["requested_at"] == "2026-12-19T00:00:00Z"
    assert payload["max_age_seconds"] == 5

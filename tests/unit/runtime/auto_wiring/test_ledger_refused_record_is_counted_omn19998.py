# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A record the ledger could not store is counted where the alarm reads (OMN-28425).

The consumer-flow alert fires on a window with no output and a handler error. A
new record at a broker position that another record holds was reported as a
duplicate instead, so its window looked healthy for three days.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.event_bus.models.model_event_headers import ModelEventHeaders
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.nodes.node_ledger_projection_compute.handlers.handler_ledger_projection import (
    HandlerLedgerProjection,
)
from omnibase_infra.nodes.node_ledger_write_effect.handlers.handler_ledger_append import (
    HandlerLedgerAppend,
)
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _make_raw_event_projection_callback,
)
from omnibase_infra.runtime.intent_effects.intent_effect_dispatch_bridge import (
    IntentEffectDispatchBridge,
)
from omnibase_infra.runtime.observability import (
    get_consumer_flow_counters,
    reset_consumer_flow_counters,
)
from omnibase_infra.runtime.service_dispatch_result_applier import (
    DispatchResultApplier,
)
from omnibase_infra.runtime.service_intent_executor import IntentExecutor
from tests.unit.runtime.auto_wiring.test_omn17214_raw_projection_flow_seam import (
    _IN_TOPIC,
    _bus,
    _frozen_engine_for,
)

pytestmark = pytest.mark.unit

_GROUP = "local.omnibase_infra.omn19998_ledger.consume.1.0.0"


@pytest.fixture(autouse=True)
def _clean_counters() -> Iterator[None]:
    reset_consumer_flow_counters()
    yield
    reset_consumer_flow_counters()


def _db_rows(rows: list[dict[str, object]]) -> MagicMock:
    return MagicMock(result=MagicMock(payload=MagicMock(rows=rows)))


@pytest.mark.parametrize(
    ("stored_at_position", "errors"),
    [
        ([{"at_position": 1, "same_record": False}], 1),
        ([{"at_position": 1, "same_record": True}], 0),
    ],
    ids=["another-record-holds-the-position", "the-same-record-again"],
)
@pytest.mark.asyncio
async def test_only_a_lost_record_is_a_handler_error(
    stored_at_position: list[dict[str, object]], errors: int
) -> None:
    append = HandlerLedgerAppend(ModelONEXContainer(), "postgresql://unused")
    append._db_handler = MagicMock(
        execute=AsyncMock(side_effect=[_db_rows([]), _db_rows(stored_at_position)])
    )
    append._initialized = True
    callback = _make_raw_event_projection_callback(
        _IN_TOPIC,
        _frozen_engine_for(HandlerLedgerProjection(ModelONEXContainer()), "ledger"),
        DispatchResultApplier(
            event_bus=_bus(),
            output_topic="",
            intent_executor=IntentExecutor(
                ModelONEXContainer(),
                {"ledger.append": IntentEffectDispatchBridge(append)},
            ),
        ),
        allowed_dispatcher_ids={"ledger"},
        consumer_group=_GROUP,
    )
    counters = get_consumer_flow_counters()
    start = datetime(2026, 12, 26, tzinfo=UTC)
    carrier = uuid4()
    counters.drain(node_id=carrier, now=start)

    await callback(
        ModelEventMessage(
            topic=_IN_TOPIC,
            value=b'{"run": "after the broker lost its log"}',
            headers=ModelEventHeaders(
                source="omn19998-test",
                event_type="omnibase-infra.gateway-heartbeat",
                correlation_id=uuid4(),
                timestamp=start,
            ),
            partition=0,
            offset="3",
        )
    )

    window = counters.drain(node_id=carrier, now=start + timedelta(seconds=30))
    assert window is not None
    [row] = [d for d in window.consumer_deltas if d.consumer_group == _GROUP]
    assert append._db_handler.execute.await_count == 2
    assert (row.messages_in, row.messages_out, row.handler_errors) == (1, 0, errors)

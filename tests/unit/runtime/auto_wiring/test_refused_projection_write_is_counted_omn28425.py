# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A projection write the database refuses is counted where the alarms read (OMN-28425).

The stall alert needs a handler error or a dead letter in the window, and the
health page compares records lost with records taken. A refused write raised past
both counters, so two projections lost every record while both readings were clean.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_infra.enums.enum_message_category import EnumMessageCategory
from omnibase_infra.errors import ProjectionNotMaterializedError
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.models.observability import ModelNodeFlowWindow
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    ProjectionDispatchSinks,
    _make_dispatch_callback,
    _make_event_bus_callback,
    _make_projection_dispatch_callback,
)
from omnibase_infra.runtime.health.projection_liveness import (
    describe_dlq_saturation,
    evaluate_projection_liveness,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.observability import (
    get_consumer_flow_counters,
    reset_consumer_flow_counters,
)
from tests.helpers.application_db_topology import (
    configure_projection_dsns,
    projection_database_target,
)

pytestmark = pytest.mark.unit

TOPIC = "onex.evt.omniintelligence.llm-call-completed.v1"
GROUP = "local.omnimarket.usage_projection.consume.1.0.0"
PROJECTION = "projection_usage_by_model_day"
_ADAPTER = (
    "omnibase_infra.runtime.auto_wiring.handler_wiring._build_projection_db_adapter"
)

Write = Callable[[], dict[str, object]]


class InsufficientPrivilegeError(Exception):
    """A driver error the runtime does not know by type."""


def _refused() -> dict[str, object]:
    raise InsufficientPrivilegeError("permission denied for table usage_calls")


def _malformed() -> dict[str, object]:
    return TypeAdapter(dict[str, object]).validate_python("not a record")


def _written() -> dict[str, object]:
    return {"rows_upserted": 1}


@pytest.fixture(autouse=True)
def _runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    configure_projection_dsns(monkeypatch, url="postgresql://unused@host/db")
    reset_consumer_flow_counters()
    with patch(_ADAPTER, side_effect=lambda *_args, **_kwargs: MagicMock()):
        yield
    reset_consumer_flow_counters()


async def _window(writes: list[Write]) -> tuple[ModelNodeFlowWindow, int]:
    """Deliver one record per write; return the closed window and the withheld count."""
    broker_down = MagicMock(spec=EventBusKafka)
    broker_down.publish = AsyncMock(side_effect=OSError("no broker"))
    pending = iter(writes)
    handler = MagicMock(spec=["handle"])
    handler.handle = lambda _input: next(pending)()
    engine = MessageDispatchEngine()
    engine.register_dispatcher(
        dispatcher_id="usage",
        dispatcher=_make_projection_dispatch_callback(
            handler,
            projection_database_target("pr_merged_events", schema="omninode_internal"),
            (TOPIC,),
            sinks=ProjectionDispatchSinks(event_bus=broker_down),
        ),
        category=EnumMessageCategory.EVENT,
        message_types=None,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="usage-route",
            topic_pattern=TOPIC,
            message_category=EnumMessageCategory.EVENT,
            dispatcher_id="usage",
        )
    )
    engine.freeze()
    callback = _make_event_bus_callback(
        TOPIC, engine, allowed_dispatcher_ids={"usage"}, consumer_group=GROUP
    )
    counters = get_consumer_flow_counters()
    start, carrier = datetime(2026, 12, 26, tzinfo=UTC), uuid4()
    counters.drain(node_id=carrier, now=start)
    withheld = 0
    for _ in writes:
        try:
            await callback(MagicMock(value=json.dumps({"id": "1"}).encode()))
        except ProjectionNotMaterializedError:
            withheld += 1
    window = counters.drain(node_id=carrier, now=start + timedelta(seconds=30))
    assert window is not None
    return window, withheld


@pytest.mark.parametrize(
    ("write", "errors", "withheld"),
    [(_refused, 1, 1), (_malformed, 1, 1), (_written, 0, 0)],
    ids=["database-refuses", "malformed-and-quarantine-fails", "row-written"],
)
@pytest.mark.asyncio
async def test_a_record_without_its_row_is_one_handler_error(
    write: Write, errors: int, withheld: int
) -> None:
    window, held = await _window([write])
    [row] = [d for d in window.consumer_deltas if d.consumer_group == GROUP]
    assert held == withheld
    assert (row.messages_in, row.messages_dlq, row.handler_errors) == (1, 0, errors)


@pytest.mark.parametrize(
    ("writes", "named"),
    [([_refused] * 12, (PROJECTION,)), ([_refused] * 11 + [_written], ())],
    ids=["every-write-refused", "one-row-written"],
)
@pytest.mark.asyncio
async def test_health_names_a_projection_that_writes_nothing(
    writes: list[Write], named: tuple[str, ...]
) -> None:
    window, _held = await _window(writes)
    verdict = evaluate_projection_liveness(
        projections=(
            ModelProjectionContractRef(name=PROJECTION, subscribe_topics=(TOPIC,)),
        ),
        attached_topics=frozenset({TOPIC}),
        flow_windows=(window,),
    )
    assert verdict.dlq_saturated_projections == named
    assert (PROJECTION in describe_dlq_saturation(verdict)) is bool(named)


class CustomerKeyRefusedError(Exception):
    """Mirror of omnimarket's class: same name and ``error_code`` (layering)."""

    error_code = "ONEX_MARKET_034_CUSTOMER_KEY_ABSENT"


@pytest.mark.asyncio
async def test_refused_write_has_its_own_count() -> None:
    window, _held = await _window([_refused] * 3 + [_malformed, _written])
    [row] = [d for d in window.consumer_deltas if d.consumer_group == GROUP]
    # The malformed event's quarantine publish fails too: an error, not a refusal.
    assert (row.messages_in, row.handler_errors, row.refused_writes) == (5, 4, 3)


@pytest.mark.asyncio
async def test_refused_write_has_its_own_count_and_a_caller_refusal_adds_none() -> None:
    """A refusal answered to a caller is a handler error and leaves health alone."""

    class _Refuses:
        async def handle(self, request: object) -> None:
            raise CustomerKeyRefusedError("ONEX_MARKET_034_CUSTOMER_KEY_ABSENT")

    engine = MessageDispatchEngine()
    engine.register_dispatcher(
        dispatcher_id="routing",
        dispatcher=_make_dispatch_callback(_Refuses(), None),
        category=EnumMessageCategory.EVENT,
        message_types=None,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="routing-route",
            topic_pattern=TOPIC,
            message_category=EnumMessageCategory.EVENT,
            dispatcher_id="routing",
        )
    )
    engine.freeze()
    callback = _make_event_bus_callback(
        TOPIC, engine, allowed_dispatcher_ids={"routing"}, consumer_group=GROUP
    )
    counters = get_consumer_flow_counters()
    start, carrier = datetime(2026, 12, 26, tzinfo=UTC), uuid4()
    counters.drain(node_id=carrier, now=start)
    for _ in range(12):
        await callback(MagicMock(value=json.dumps({"id": "1"}).encode()))
    window = counters.drain(node_id=carrier, now=start + timedelta(seconds=30))
    assert window is not None
    [row] = [d for d in window.consumer_deltas if d.consumer_group == GROUP]
    verdict = evaluate_projection_liveness(
        projections=(
            ModelProjectionContractRef(name=PROJECTION, subscribe_topics=(TOPIC,)),
        ),
        attached_topics=frozenset({TOPIC}),
        flow_windows=(window,),
    )
    assert (row.messages_in, row.handler_errors, row.refused_writes) == (12, 12, 0)
    assert verdict.saturation_evaluated
    assert verdict.dlq_saturated_projections == ()

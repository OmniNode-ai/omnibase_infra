# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A database without a node's newest step loses records, and the count says so (OMN-28425).

The vendored steps run against a throwaway PostgreSQL up to, and then including,
the one that was missing on a lab database. Before it every write is refused and
counted; after it the same record is written.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_infra.enums.enum_message_category import EnumMessageCategory
from omnibase_infra.errors import ProjectionNotMaterializedError
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _make_event_bus_callback,
    _make_projection_dispatch_callback,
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

if TYPE_CHECKING:
    from tests.integration.migrations.conftest import EphemeralPostgres

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_NODES = Path(__file__).resolve().parents[3] / "docker/migrations/forward/nodes"
_ADAPTER = (
    "omnibase_infra.runtime.auto_wiring.handler_wiring._build_projection_db_adapter"
)
GROUP = "local.omnimarket.projection.consume.1.0.0"
TOPIC = "onex.evt.omnimarket.projection-input.v1"


class Case(NamedTuple):
    node: str
    missing: str
    fenced: tuple[str, ...]
    role: str
    write: str
    refusal: str


_VERDICTS = Case(
    node="node_projection_dod_verdict",
    missing="0005",
    fenced=(),
    role="omninode_runtime",
    write=(
        "INSERT INTO omninode_internal.dod_verify_criterion_verdicts"
        " (ticket_id, correlation_id, completed_at, criterion_label, verdict,"
        " projected_at) VALUES ('T-1', '00000000-0000-0000-0000-000000000001',"
        " now(), 'AC1', 'verified', now()) ON CONFLICT DO NOTHING"
    ),
    refusal="does not exist",
)
_USAGE = Case(
    node="node_projection_usage_by_model_day",
    missing="0006",
    fenced=("0001",),
    role="tenant_projection_writer",
    write=(
        "LOCK TABLE public.usage_by_model_day_calls IN ROW EXCLUSIVE MODE;"
        "INSERT INTO public.usage_by_model_day_calls (call_id, tenant_id, usage_day,"
        " model_id, input_tokens, output_tokens, cost_usd, occurred_at)"
        " VALUES ('c-1', 't-1', current_date, 'm-1', 1, 1, 0, now())"
        " ON CONFLICT (call_id) DO NOTHING"
    ),
    refusal="permission denied for table usage_by_model_day_calls",
)


@pytest.fixture(autouse=True)
def _runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    configure_projection_dsns(monkeypatch, url="postgresql://unused@host/db")
    reset_consumer_flow_counters()
    yield
    reset_consumer_flow_counters()


def _apply(server: EphemeralPostgres, *args: str) -> None:
    applied = server.psql("-v", "ON_ERROR_STOP=1", *args)
    assert applied.returncode == 0, applied.stderr


@pytest.mark.parametrize("case", [_VERDICTS, _USAGE], ids=["verdicts", "usage"])
@pytest.mark.asyncio
async def test_a_missing_step_is_counted_and_the_step_cures_it(
    case: Case, ephemeral_postgres: EphemeralPostgres
) -> None:
    _apply(
        ephemeral_postgres,
        "-c",
        "CREATE ROLE omninode_runtime; CREATE ROLE tenant_projection_writer;"
        " CREATE SCHEMA omninode_internal",
    )
    for step in sorted((_NODES / case.node).glob("*.sql")):
        if step.name[:4] < case.missing and step.name[:4] not in case.fenced:
            _apply(ephemeral_postgres, "-f", str(step))

    def handle(_input: object) -> dict[str, object]:
        connection = ephemeral_postgres.connect()
        try:
            with connection, connection.cursor() as cursor:
                cursor.execute(f"SET ROLE {case.role}")
                cursor.execute(case.write)
                return {"rows_upserted": cursor.rowcount}
        finally:
            connection.close()

    engine = MessageDispatchEngine()
    engine.register_dispatcher(
        dispatcher_id="projection",
        dispatcher=_make_projection_dispatch_callback(
            MagicMock(spec=["handle"], handle=handle),
            projection_database_target("pr_merged_events", schema="omninode_internal"),
            (TOPIC,),
        ),
        category=EnumMessageCategory.EVENT,
        message_types=None,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="projection-route",
            topic_pattern=TOPIC,
            message_category=EnumMessageCategory.EVENT,
            dispatcher_id="projection",
        )
    )
    engine.freeze()
    callback = _make_event_bus_callback(
        TOPIC, engine, allowed_dispatcher_ids={"projection"}, consumer_group=GROUP
    )
    counters = get_consumer_flow_counters()
    start, carrier = datetime(2026, 12, 26, tzinfo=UTC), uuid4()
    counters.drain(node_id=carrier, now=start)
    record = MagicMock(value=json.dumps({"id": "1"}).encode())

    def errors(tick: int) -> int:
        window = counters.drain(node_id=carrier, now=start + timedelta(seconds=tick))
        assert window is not None
        [row] = [d for d in window.consumer_deltas if d.consumer_group == GROUP]
        assert row.messages_in == 1
        return row.handler_errors

    with patch(_ADAPTER, side_effect=lambda *_args, **_kwargs: MagicMock()):
        with pytest.raises(ProjectionNotMaterializedError, match=case.refusal):
            await callback(record)
        assert errors(30) == 1

        [step] = (_NODES / case.node).glob(f"{case.missing}_*.sql")
        _apply(ephemeral_postgres, "-f", str(step))
        await callback(record)
        assert errors(60) == 0

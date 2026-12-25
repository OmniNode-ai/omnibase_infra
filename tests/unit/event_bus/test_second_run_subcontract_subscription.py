# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28337: a subscription made from a subcontract follows its contract.

``EventBusSubcontractWiring`` subscriptions run here on the real consume loop of
``EventBusKafka`` over a fake partition. ``subscribe`` registers the callback
itself, so the group id is the one the bus derived; only the consumer start is
replaced. The result applier fails every time, which is what raises back to the
bus on this path.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from aiokafka import AIOKafkaConsumer

import omnibase_infra.event_bus.event_bus_kafka as bus_module
from omnibase_core.models.contracts.subcontracts import ModelEventBusSubcontract
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.enums import EnumDispatchStatus
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    EventBusSubcontractWiring,
    load_event_bus_subcontract,
)
from tests.unit.event_bus.test_ebp1_first_delivery_nack import (
    _Consumer,
    _Partition,
    _record,
)

pytestmark = pytest.mark.unit

DLQ = "dlq-events"
NODE = "node_second_run"
_DB_ERROR_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_db_error_linear_effect/contract.yaml"
)
_CONTRACT_TOPICS = load_event_bus_subcontract(_DB_ERROR_CONTRACT)
assert _CONTRACT_TOPICS is not None
# A declared topic, read from its contract: the loader takes no other shape.
TOPIC = _CONTRACT_TOPICS.subscribe_topics[0]

_EVENT_BUS = f"""
name: {NODE}
event_bus:
  version: {{major: 1, minor: 0, patch: 0}}
  subscribe_topics: ["{TOPIC}"]
"""

_ONE_RUN = [
    pytest.param("", id="nothing_said"),
    pytest.param("descriptor: {idempotent: false}\n", id="idempotent_false"),
    pytest.param(
        "failed_delivery: {redeliver: false, reason: it writes twice}\n",
        id="block_false",
    ),
]
_THREE_RUNS = [
    pytest.param("descriptor: {idempotent: true}\n", id="idempotent_true"),
    pytest.param("failed_delivery: {redeliver: true}\n", id="block_true"),
]


class _Engine:
    """A dispatch engine that succeeds, counting its calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def dispatch(self, topic: str, envelope: object) -> MagicMock:
        self.calls += 1
        return MagicMock(status=EnumDispatchStatus.SUCCESS)


class _Run:
    """One bus the wiring subscribes, with the dead letters its producer sent."""

    def __init__(self, subcontract: ModelEventBusSubcontract) -> None:
        self.subcontract = subcontract
        self.partition = _Partition(500)
        self.engine = _Engine()
        self.dead_letters: list[dict[str, Any]] = []
        self.group = ""

    async def __aenter__(self) -> _Run:
        producer = AsyncMock()
        producer._closed = False

        async def _send(topic: str, **kwargs: Any) -> asyncio.Future[Any]:
            if topic == DLQ:
                self.dead_letters.append(json.loads(kwargs["value"]))
            sent: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
            sent.set_result(SimpleNamespace(topic=topic, partition=0, offset=1))
            return sent

        producer.send = AsyncMock(side_effect=_send)
        producer.send_and_wait = AsyncMock(side_effect=_send)
        config = ModelKafkaEventBusConfig(
            bootstrap_servers="localhost:9092",
            environment="dev",
            dead_letter_topic=DLQ,
            consumer_poll_timeout_ms=100,
            consumer_in_flight_delivery_limit=3,
        )
        with patch.object(bus_module, "AIOKafkaProducer", return_value=producer):
            self.bus = EventBusKafka(config=config)
            await self.bus.start()

        record = _record(500)
        record.topic = self.subcontract.subscribe_topics[0]
        record.value = (
            ModelEventEnvelope[object](payload={"n": 1}).model_dump_json().encode()
        )
        consumer = _TopicConsumer(self.partition, record)

        async def _start_consumer(topic: str, group_id: str, **_: Any) -> None:
            key = (topic, group_id)
            self.group = group_id
            self.bus._pending_consumer_keys.discard(key)
            self.bus._group_consumers[key] = cast("AIOKafkaConsumer", consumer)
            self.bus._group_consumer_tasks[key] = asyncio.create_task(
                self.bus._consume_loop(topic, group_id, uuid4())
            )

        applier = MagicMock()
        applier.apply = AsyncMock(side_effect=RuntimeError("publish failed"))
        wiring = EventBusSubcontractWiring(
            event_bus=self.bus,
            dispatch_engine=self.engine,
            environment="dev",
            node_name=NODE,
            service="svc",
            version="v1",
            result_applier=applier,
        )
        with patch.object(self.bus, "_start_consumer_with_retry", _start_consumer):
            await wiring.wire_subscriptions(self.subcontract, node_name=NODE)
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.bus.close()

    async def until_committed(self, offset: int) -> None:
        async with asyncio.timeout(5):
            while self.partition.committed.offset < offset:
                await asyncio.sleep(0.005)


class _TopicConsumer(_Consumer):
    """The exemplar's consumer, handing out one prepared record."""

    def __init__(self, partition: _Partition, record: MagicMock) -> None:
        super().__init__(partition)
        self.record = record

    async def getmany(self, *args: Any, **kwargs: Any) -> Any:
        batch = await super().getmany(*args, **kwargs)
        return {tp: [self.record] for tp in batch}


@pytest.fixture(autouse=True)
def _no_rewind_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)


def _load(tmp_path: Path, statement: str) -> ModelEventBusSubcontract:
    path = tmp_path / "contract.yaml"
    path.write_text(_EVENT_BUS + statement)
    subcontract = load_event_bus_subcontract(path)
    assert subcontract is not None
    return subcontract


async def _runs(subcontract: ModelEventBusSubcontract) -> _Run:
    async with _Run(subcontract) as run:
        await run.until_committed(501)
    return run


@pytest.mark.asyncio
@pytest.mark.parametrize("statement", _ONE_RUN)
async def test_second_run_subcontract_refused_runs_once(
    tmp_path: Path, statement: str
) -> None:
    run = await _runs(_load(tmp_path, statement))

    assert run.engine.calls == 1
    [letter] = run.dead_letters
    assert letter["failure_class"] == "redelivery_declined"
    assert "redelivery declined: " in json.dumps(letter)


@pytest.mark.asyncio
@pytest.mark.parametrize("statement", _THREE_RUNS)
async def test_second_run_subcontract_safe_runs_to_the_limit(
    tmp_path: Path, statement: str
) -> None:
    run = await _runs(_load(tmp_path, statement))

    assert run.engine.calls == 3
    [letter] = run.dead_letters
    assert letter["failure_class"] == "failed_delivery_exhausted"


@pytest.mark.asyncio
async def test_second_run_subcontract_real_db_error_contract_runs_once() -> None:
    subcontract = load_event_bus_subcontract(_DB_ERROR_CONTRACT)
    assert subcontract is not None

    run = await _runs(subcontract)

    assert run.engine.calls == 1
    [letter] = run.dead_letters
    assert letter["failure_class"] == "redelivery_declined"


def test_second_run_subcontract_yaml_cannot_set_the_contract_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "contract.yaml"
    path.write_text(_EVENT_BUS + "  contract_path: /elsewhere\n")

    assert load_event_bus_subcontract(path) is None


@pytest.mark.asyncio
async def test_second_run_subcontract_states_one_line_per_topic(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    await _runs(_load(tmp_path, "failed_delivery: {redeliver: true}\n"))

    lines = [r.getMessage() for r in caplog.records]
    [line] = [m for m in lines if m.startswith("Failed delivery stated:")]
    assert f"topic={TOPIC} " in line
    assert "redeliver=True" in line


def _unstated_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("failed_delivery_unstated ")
    ]


@pytest.mark.asyncio
async def test_second_run_unstated_is_counted_and_warned_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = _load(tmp_path, "")
    built = ModelEventBusSubcontract.model_validate(
        loaded.model_dump(include=set(ModelEventBusSubcontract.model_fields))
    )

    run = await _runs(built)

    assert run.engine.calls == 3
    assert run.bus._failed_deliveries.unstated_redeliveries() == {(TOPIC, run.group): 2}
    [line] = _unstated_lines(caplog)
    assert f"topic={TOPIC} group={run.group}" in line


@pytest.mark.asyncio
async def test_second_run_unstated_is_not_counted_once_stated_safe(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = await _runs(_load(tmp_path, "descriptor: {idempotent: true}\n"))

    assert run.engine.calls == 3
    assert run.bus._failed_deliveries.unstated_redeliveries() == {}
    assert _unstated_lines(caplog) == []

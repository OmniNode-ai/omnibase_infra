# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260: the ``failed_delivery`` contract key and how it reaches the bus.

A declaration that is misread as absent repeats an outside write, so a malformed
one and a bus that cannot honour one are both refused.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import ValidationError

import omnibase_infra
import omnibase_infra.event_bus.event_bus_kafka as bus_module
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.handlers.handler_contract_subscribe_preflight import (
    HandlerContractSubscribePreflight,
)
from omnibase_infra.models.event_bus.model_contract_subscribe_preflight_request import (
    ModelContractSubscribePreflightRequest,
)
from omnibase_infra.models.event_bus.model_failed_delivery_policy import (
    ModelFailedDeliveryPolicy,
    load_failed_delivery_policy,
)
from omnibase_infra.protocols import ProtocolFailedDeliveryDeclarer
from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
    ModelConsumeConcurrency,
)
from scripts import dlq_replay
from tests.unit.event_bus.test_ebp1_first_delivery_nack import (
    GROUP,
    TOPIC,
    _Partition,
    _Process,
)

pytestmark = pytest.mark.unit

DECLINED = ModelFailedDeliveryPolicy(redeliver=False, reason="A second comment.")


def _contract(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text("name: node_x\n" + body, encoding="utf-8")
    return path


IDEMPOTENT = "descriptor:\n  idempotent: true\n"
NOT_IDEMPOTENT = "descriptor:\n  idempotent: false\n"
BLOCK_YES = "failed_delivery:\n  redeliver: true\n"
BLOCK_NO = "failed_delivery:\n  redeliver: false\n  reason: A second comment.\n"


def test_absent_file_redelivers(tmp_path: Path) -> None:
    """A contract made in memory: nothing was read from it."""
    assert load_failed_delivery_policy(tmp_path / "none.yaml").redeliver is True


@pytest.mark.parametrize(
    ("body", "redeliver", "derived"),
    [
        (IDEMPOTENT, True, True),
        (NOT_IDEMPOTENT, False, True),
        ("", False, True),
        ("descriptor:\n  node_archetype: orchestrator\n", False, True),
        ("idempotent: true\n", False, True),
        (NOT_IDEMPOTENT + BLOCK_YES, True, False),
        (IDEMPOTENT + BLOCK_NO, False, False),
    ],
    ids=[
        "idempotent_true",
        "idempotent_false",
        "nothing_said",
        "descriptor_without_the_word",
        "top_level_word_is_not_a_statement",
        "block_true_wins",
        "block_false_wins",
    ],
)
def test_second_run_is_allowed_only_on_the_contracts_word(
    tmp_path: Path, body: str, redeliver: bool, derived: bool
) -> None:
    policy = load_failed_delivery_policy(_contract(tmp_path, body))
    assert (policy.redeliver, policy.derived) == (redeliver, derived)


@pytest.mark.parametrize(
    ("body", "statement"),
    [
        ("", "does not say descriptor.idempotent: true"),
        (NOT_IDEMPOTENT, "says descriptor.idempotent: false"),
    ],
    ids=["nothing_said", "false"],
)
def test_second_run_refusal_names_the_missing_statement(
    tmp_path: Path, body: str, statement: str
) -> None:
    assert statement in load_failed_delivery_policy(_contract(tmp_path, body)).reason


@pytest.mark.parametrize(
    "body",
    [
        "descriptor:\n  idempotent: 'true'\n",
        "descriptor:\n  idempotent: 1\n",
        "descriptor:\n  idempotent:\n",
        "failed_delivery:\n  redeliver: true\n  derived: true\n",
    ],
    ids=["text", "number", "empty", "block_cannot_claim_to_be_derived"],
)
def test_second_run_word_that_is_not_a_boolean_is_refused(
    tmp_path: Path, body: str
) -> None:
    with pytest.raises(ValueError):
        load_failed_delivery_policy(_contract(tmp_path, body))


def _preflight(tmp_path: Path, body: str, bus: object) -> Any:
    return HandlerContractSubscribePreflight(
        event_bus=bus,
        contract_name="node_x",
        consumer_group=GROUP,
        concurrency=ModelConsumeConcurrency(),
        handover=None,
        environment="local",
        failed_delivery=load_failed_delivery_policy(_contract(tmp_path, body)),
    )


def test_second_run_derived_refusal_on_a_deaf_bus_warns_and_wires(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _preflight(tmp_path, "", object())
    [warning] = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "node_x" in warning.getMessage()
    assert "object" in warning.getMessage()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "deliveries", "failure_class"),
    [
        ("", 1, "redelivery_declined"),
        (NOT_IDEMPOTENT, 1, "redelivery_declined"),
        (IDEMPOTENT, 3, "failed_delivery_exhausted"),
    ],
    ids=["nothing_said", "false", "true"],
)
async def test_second_run_through_the_real_consume_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    body: str,
    deliveries: int,
    failure_class: str,
) -> None:
    """Contract file to loader to preflight to ``EventBusKafka``'s consume loop."""
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)

    async def _raises(_offset: int, _delivery: int) -> None:
        raise RuntimeError("handler")

    async def _declare(bus: EventBusKafka) -> None:
        await _preflight(tmp_path, body, bus).handle(
            ModelContractSubscribePreflightRequest(topic=TOPIC)
        )

    partition = _Partition(500)
    async with _Process(partition, _raises, declare=_declare) as process:
        await process.until_committed(501)

        assert partition.delivered == [500] * deliveries
        [letter] = process.dead_letters
        assert letter["failure_class"] == failure_class
        if failure_class == "redelivery_declined":
            assert "descriptor.idempotent" in letter["failure_reason"]
            assert "handler" in letter["failure_reason"]


@pytest.mark.asyncio
async def test_second_run_refusal_outlives_a_new_subscribe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second subscribe or an unsubscribe does not forget what was declared."""
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)

    async def _raises(_offset: int, _delivery: int) -> None:
        raise RuntimeError("handler")

    async def _noop(_message: object) -> None:
        return None

    async def _declare(bus: EventBusKafka) -> None:
        await _preflight(tmp_path, "", bus).handle(
            ModelContractSubscribePreflightRequest(topic=TOPIC)
        )
        with patch.object(bus, "_start_consumer_with_retry", AsyncMock()):
            with patch.object(bus, "_stop_consumer_for_topic", AsyncMock()):
                handle = await bus.subscribe(TOPIC, group_id=GROUP, on_message=_noop)
                await handle.stop()
                await bus.subscribe(TOPIC, group_id=GROUP, on_message=_noop)

    partition = _Partition(500)
    async with _Process(partition, _raises, declare=_declare) as process:
        await process.until_committed(501)

        assert partition.delivered == [500]
        [letter] = process.dead_letters
        assert letter["failure_class"] == "redelivery_declined"
        assert "descriptor.idempotent" in letter["failure_reason"]
        assert "handler" in letter["failure_reason"]


@pytest.mark.asyncio
async def test_second_run_is_not_made_by_the_inmemory_bus(tmp_path: Path) -> None:
    """The in-memory bus accepts the refusal and hands a failed record over once."""
    calls: list[int] = []

    async def _raises(_message: object) -> None:
        calls.append(1)
        raise RuntimeError("handler")

    bus = EventBusInmemory()
    await bus.start()
    await _preflight(tmp_path, "", bus).handle(
        ModelContractSubscribePreflightRequest(topic=TOPIC)
    )
    await bus.subscribe(TOPIC, group_id=GROUP, on_message=_raises)
    await bus.publish(TOPIC, None, b"{}")
    await bus.close()

    assert calls == [1]


@pytest.mark.asyncio
async def test_second_run_is_refused_for_the_ticket_making_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shipped contract that says nothing: a second run could file a second ticket."""
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)
    contract = (
        Path(omnibase_infra.__file__).parent
        / "nodes/node_db_error_linear_effect/contract.yaml"
    )
    assert contract.is_file()

    async def _raises(_offset: int, _delivery: int) -> None:
        raise RuntimeError("handler")

    async def _declare(bus: EventBusKafka) -> None:
        await HandlerContractSubscribePreflight(
            event_bus=bus,
            contract_name=contract.parent.name,
            consumer_group=GROUP,
            concurrency=ModelConsumeConcurrency(),
            handover=None,
            environment="local",
            failed_delivery=load_failed_delivery_policy(contract),
        ).handle(ModelContractSubscribePreflightRequest(topic=TOPIC))

    partition = _Partition(500)
    async with _Process(partition, _raises, declare=_declare) as process:
        await process.until_committed(501)

        assert partition.delivered == [500]
        [letter] = process.dead_letters
        assert letter["failure_class"] == "redelivery_declined"


@pytest.mark.asyncio
async def test_second_run_declined_record_is_listed_by_the_dead_letter_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``scripts/dlq_replay.py --dlq-topic <topic> list`` names the class."""
    monkeypatch.setattr(bus_module, "DLQ_UNPERSISTED_REWIND_BACKOFF_SECONDS", 0.0)

    async def _raises(_offset: int, _delivery: int) -> None:
        raise RuntimeError("handler")

    async def _declare(bus: EventBusKafka) -> None:
        await _preflight(tmp_path, "", bus).handle(
            ModelContractSubscribePreflightRequest(topic=TOPIC)
        )

    partition = _Partition(500)
    async with _Process(partition, _raises, declare=_declare) as process:
        await process.until_committed(501)
        [letter] = process.dead_letters

    async def _records() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(value=json.dumps(letter).encode(), offset=0, partition=0)

    class _Reader(dlq_replay.DLQConsumer):
        async def start(self) -> None:
            self._started = True
            self._consumer = _records()

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(dlq_replay, "DLQConsumer", _Reader)
    args = dlq_replay.create_parser().parse_args(
        ["--bootstrap-servers", "localhost:9092", "--dlq-topic", "dlq", "list"]
    )

    assert await dlq_replay.cmd_list(args) == 0
    assert "failure_class=redelivery_declined" in capsys.readouterr().out


def test_declared_key_is_read(tmp_path: Path) -> None:
    body = "failed_delivery:\n  redeliver: false\n  reason: A second comment.\n"
    assert load_failed_delivery_policy(_contract(tmp_path, body)) == DECLINED


@pytest.mark.parametrize(
    "body",
    [
        "failed_delivery:\n  redeliver: false\n",
        "failed_delivery:\n  redeliver: 0\n  reason: r\n",
        "failed_delivery:\n  redelivers: false\n  reason: r\n",
        "failed_delivery: false\n",
        "failed_delivery:\n",
    ],
    ids=["no_reason", "not_a_boolean", "misspelt", "not_a_mapping", "empty"],
)
def test_a_malformed_declaration_is_refused(tmp_path: Path, body: str) -> None:
    with pytest.raises(ValidationError):
        load_failed_delivery_policy(_contract(tmp_path, body))


def test_both_buses_accept_the_declaration() -> None:
    assert issubclass(EventBusKafka, ProtocolFailedDeliveryDeclarer)
    assert isinstance(EventBusInmemory(), ProtocolFailedDeliveryDeclarer)


@pytest.mark.asyncio
async def test_preflight_declares_it_for_the_subscription() -> None:
    bus = Mock(spec=EventBusInmemory)
    preflight = HandlerContractSubscribePreflight(
        event_bus=bus,
        contract_name="node_x",
        consumer_group="group",
        concurrency=ModelConsumeConcurrency(),
        handover=None,
        environment="local",
        failed_delivery=DECLINED,
    )
    await preflight.handle(ModelContractSubscribePreflightRequest(topic="t"))
    bus.declare_failed_delivery.assert_called_once_with(
        topic="t", group_id="group", redeliver=False, reason=DECLINED.reason
    )


def test_preflight_refuses_a_bus_that_cannot_honour_it() -> None:
    with pytest.raises(TypeError, match="A second comment"):
        HandlerContractSubscribePreflight(
            event_bus=object(),
            contract_name="node_x",
            consumer_group="group",
            concurrency=ModelConsumeConcurrency(),
            handover=None,
            environment="local",
            failed_delivery=DECLINED,
        )

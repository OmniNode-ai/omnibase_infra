# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260: the ``failed_delivery`` contract key and how it reaches the bus.

A declaration that is misread as absent repeats an outside write, so a malformed
one and a bus that cannot honour one are both refused.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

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

pytestmark = pytest.mark.unit

DECLINED = ModelFailedDeliveryPolicy(redeliver=False, reason="A second comment.")


def _contract(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text("name: node_x\n" + body, encoding="utf-8")
    return path


def test_absent_key_and_absent_file_redeliver(tmp_path: Path) -> None:
    assert load_failed_delivery_policy(_contract(tmp_path, "")).redeliver is True
    assert load_failed_delivery_policy(tmp_path / "none.yaml").redeliver is True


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
        topic="t", group_id="group", redeliver=False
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

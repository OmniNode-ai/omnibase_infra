# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: a composed lazy-start boot retries a wake that ran out its budget.

The boot is wired as the kernel wires it (``wire_from_manifest`` creates the front
door). The first build of the dormant reducer runs past the wake budget and fails, so
the first wake is recorded as failed; the background retry then wakes it without a second message and
``/ready``'s ``lazy_start`` block reads it as serving with no recorded failure.

RED at the merge base: ``ModelLazyStartPolicy`` has no ``wake_retries`` and the
contract stays in ``wake_failures`` until the next message.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
    ProtocolEventBusSubscriber,
)
from omnibase_infra.handlers.lazy_start_boot_split import boot_manifest
from omnibase_infra.handlers.lazy_start_front_door import LazyStartFrontDoor
from omnibase_infra.handlers.lazy_start_publish_gate import _GATE_ATTRIBUTE
from omnibase_infra.protocols.protocol_lazy_start_transaction import (
    ProtocolLazyStartTransaction,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.models import ModelAutoWiringManifest
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from tests.helpers.consumer_attach_caller_args import gate_for_names
from tests.integration.runtime.test_lazy_start_composed_boot_handover_omn21753 import (
    INGRESS_CONTRACT,
    REDUCER,
    REDUCER_TOPIC,
    _dormant,
    _HandoverInmemoryBus,
    lane,
)

pytestmark = pytest.mark.integration

__all__ = ["lane"]


class _SlowFirstBuild:
    """Wraps the real transaction; its first build runs past the wake budget and then fails."""

    def __init__(
        self, inner: ProtocolLazyStartTransaction, first_build_seconds: float
    ) -> None:
        self._inner = inner
        self._seconds = first_build_seconds
        self.builds = 0

    async def build(self, contract_name: str) -> None:
        self.builds += 1
        if self.builds == 1:
            await asyncio.sleep(self._seconds)
            raise TimeoutError("first build ran past the wake budget and failed")
        await self._inner.build(contract_name)

    async def attach(self, contract_name: str) -> None:
        await self._inner.attach(contract_name)

    async def rollback(self, contract_name: str) -> None:
        await self._inner.rollback(contract_name)

    async def deliver(self, contract_name: str, topic: str, envelope: object) -> object:
        return await self._inner.deliver(contract_name, topic, envelope)


@pytest.mark.asyncio
async def test_composed_wake_over_budget_is_retried_and_serves(
    lane: Path, tmp_path: Path
) -> None:
    ingress = discover_contracts_from_paths([INGRESS_CONTRACT]).contracts[0]
    reducer = _dormant(tmp_path, REDUCER, REDUCER_TOPIC, handover=True, importable=True)
    boot = boot_manifest(ModelAutoWiringManifest(contracts=(ingress, reducer)))

    bus = _HandoverInmemoryBus()
    await bus.start()
    container = ModelONEXContainer()
    assert container.service_registry is not None
    key: type[object] = ProtocolEventBusSubscriber
    await container.service_registry.register_instance(key, bus)
    report = await wire_from_manifest(
        boot,
        MessageDispatchEngine(),
        environment="local",
        subscribe_immediately=False,
        container=container,
        event_bus=bus,
    )
    assert report.total_failed == 0
    front_door = getattr(bus.publish, _GATE_ATTRIBUTE).__self__
    assert isinstance(front_door, LazyStartFrontDoor)

    front_door._policy = front_door._policy.model_copy(
        update={
            "budget_seconds": 1.0,
            "wake_retries": 3,
            "wake_retry_backoff_seconds": 0.01,
        }
    )
    front_door._transaction = _SlowFirstBuild(front_door._transaction, 1.5)

    await bus.publish(REDUCER_TOPIC, None, b"{}")
    assert REDUCER in front_door.wake_failures

    for _ in range(600):
        if REDUCER in front_door.serving:
            break
        await asyncio.sleep(0.01)

    ready, detail = gate_for_names(()).probe()
    assert ready is True
    block = detail["lazy_start"]
    assert isinstance(block, dict)
    assert block["serving_contracts"] == [REDUCER]
    assert block["wake_failures"] == {}
    await bus.close()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: a wake that runs out its budget once is retried and then serves.

Measured on the dev runtime after a roll: a lazy-start projection whose wake took
longer than the 30 s budget was recorded in ``wake_failures`` and never woken
again until the next message, which held the runtime docker-unhealthy for minutes.
The front door now retries the wake in the background (the first retry at once,
the rest after a doubling backoff) and counts a wake-failed contract as dormant
until two budgets have passed since the failure.

RED at the merge base: ``ModelLazyStartPolicy`` has no ``wake_retries`` and a
wake-failed contract leaves ``awaiting_first_request`` at once.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers.lazy_start_front_door import LazyStartFrontDoor
from omnibase_infra.models.lazy_start import ModelLazyStartPolicy
from omnibase_infra.runtime.auto_wiring.models import (
    ModelContractVersion,
    ModelDiscoveredContract,
    ModelEventBusWiring,
)

pytestmark = pytest.mark.unit

SLOW = "node_wake_retry_slow"
TOPIC = "onex.cmd.platform.node-wake-retry-slow.v1"


def _contract(tmp_path: Path) -> ModelDiscoveredContract:
    path = tmp_path / SLOW / "contract.yaml"
    path.parent.mkdir()
    path.write_text(f"name: {SLOW}\n", encoding="utf-8")
    return ModelDiscoveredContract(
        name=SLOW,
        node_type="EFFECT_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=path,
        entry_point_name=SLOW,
        package_name="omnibase_infra",
        event_bus=ModelEventBusWiring(subscribe_topics=(TOPIC,), publish_topics=()),
    )


class _SlowOnceTransaction:
    """The first build runs past the budget; every later build is instant."""

    def __init__(self, first_build_seconds: float) -> None:
        self.first_build_seconds = first_build_seconds
        self.builds = 0

    async def build(self, contract_name: str) -> None:
        self.builds += 1
        if self.builds == 1:
            await asyncio.sleep(self.first_build_seconds)

    async def attach(self, contract_name: str) -> None:
        return None

    async def rollback(self, contract_name: str) -> None:
        return None

    async def deliver(self, contract_name: str, topic: str, envelope: object) -> object:
        return None


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _door(
    tmp_path: Path, transaction: _SlowOnceTransaction, clock: _Clock
) -> LazyStartFrontDoor:
    policy = ModelLazyStartPolicy(
        ingress_contract="node_ingress",
        budget_seconds=0.05,
        max_retries=0,
        wake_retries=4,
        wake_retry_backoff_seconds=0.01,
    )
    return LazyStartFrontDoor(
        transaction, {SLOW: _contract(tmp_path)}, policy, clock=clock
    )


async def test_wake_over_budget_once_then_succeeds_serves_without_a_new_message(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    door = _door(tmp_path, _SlowOnceTransaction(0.12), clock)

    assert await door.wake_for_topic(TOPIC) is False
    assert SLOW in door.wake_failures
    # Failed wake, no time passed: still dormant, not judged by the registry.
    assert SLOW in door.awaiting_first_request

    for _ in range(100):
        if SLOW in door.serving:
            break
        await asyncio.sleep(0.01)

    assert SLOW in door.serving
    assert door.wake_failures == {}
    assert SLOW not in door.awaiting_first_request


async def test_wake_failed_contract_is_dormant_until_two_budgets_pass(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    door = _door(tmp_path, _SlowOnceTransaction(30.0), clock)
    door_policy_retries = door._policy.model_copy(update={"wake_retries": 0})
    door._policy = door_policy_retries  # no retry: pin the failure itself

    assert await door.wake_for_topic(TOPIC) is False
    assert SLOW in door.wake_failures

    clock.now = 0.05 * 2 - 0.001
    assert SLOW in door.awaiting_first_request
    clock.now = 0.05 * 2
    assert SLOW not in door.awaiting_first_request, (
        "after two budgets a failed wake is judged by the live registry"
    )

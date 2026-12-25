# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime-wired drain-proof gate can read the old group's lag (OMN-21050).

The kernel builds the executor's admin client and consumer itself and never
started either, so on the lab every CUTOVER died in the client
(``NodeNotReadyError``) before the gate reached a decision. The other executor
tests hand the handler a fake gate and cannot see that seam.

Here the REAL ``contract.yaml`` is wired through ``_prepare_handler_wiring`` with
the REAL dependency builder, adapter, observer and gate. Only the two aiokafka
classes are replaced, by fakes that keep the client's rule: no request before
``start()``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from aiokafka import TopicPartition
from aiokafka.errors import NodeNotReadyError
from aiokafka.structs import OffsetAndMetadata

from omnibase_core.enums.enum_cutover_criterion import EnumCutoverCriterion
from omnibase_core.enums.enum_migration_phase import EnumMigrationPhase
from omnibase_core.models.contracts.model_topic_migration_contract import (
    ModelTopicMigrationContract,
)
from omnibase_core.models.contracts.model_topic_schema_binding import (
    ModelTopicSchemaBinding,
)
from omnibase_core.models.primitives.model_semver import ModelSemVer
from omnibase_core.services.service_handler_resolver import ServiceHandlerResolver
from omnibase_core.services.service_local_handler_ownership_query import (
    ServiceLocalHandlerOwnershipQuery,
)

# Imported before the fixture patches aiokafka: a module first imported under the
# patch would keep the fake consumer class for every later test in the process.
from omnibase_infra.handlers import handler_contract_subscribe_preflight
from omnibase_infra.nodes.node_topic_migration_executor_effect.models.model_topic_migration_command import (
    ModelTopicMigrationCommand,
)
from omnibase_infra.nodes.node_topic_migration_executor_effect.models.model_topic_migration_lifecycle_event import (
    ModelTopicMigrationLifecycleEvent,
)
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import (
    _prepare_handler_wiring,
    wire_from_manifest,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.topics.topic_namespace import apply_topic_namespace

pytestmark = pytest.mark.integration

_CONTRACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/omnibase_infra/nodes/node_topic_migration_executor_effect/contract.yaml"
)
_OLD_TOPIC = "onex.evt.labproof.omn21050-old.v1"
_OLD_GROUP = "local.labproof.omn21050-old.consume.v1"
_COMMITTED = 3


class _Bus:
    """The bus surface boot wiring needs: it subscribes and publishes nothing."""

    async def publish_envelope(self, *_: object, **__: object) -> None:
        raise AssertionError("boot wiring publishes nothing")

    async def publish(self, *_: object, **__: object) -> None:
        raise AssertionError("boot wiring publishes nothing")

    async def get_consumer_groups(self) -> dict[object, object]:
        return {}

    async def subscribe(
        self, *_: object, **__: object
    ) -> Callable[[], Awaitable[None]]:
        async def unsubscribe() -> None:
            return None

        return unsubscribe


class _FakeAdmin:
    """``AIOKafkaAdminClient`` as far as the lag path goes."""

    def __init__(self, **_: object) -> None:
        self.starts = 0

    async def start(self) -> None:
        self.starts += 1

    async def list_consumer_group_offsets(
        self, group_id: str, **_: object
    ) -> dict[TopicPartition, OffsetAndMetadata]:
        if not self.starts:
            raise NodeNotReadyError("admin client was never started")
        assert group_id == _OLD_GROUP
        partition = TopicPartition(apply_topic_namespace(_OLD_TOPIC), 0)
        return {partition: OffsetAndMetadata(_COMMITTED, "")}


class _FakeConsumer:
    """``AIOKafkaConsumer`` as far as the lag path goes; ``start`` is once only."""

    log_end = _COMMITTED

    def __init__(self, **_: object) -> None:
        self.starts = 0

    async def start(self) -> None:
        assert not self.starts, "Did you call `start` twice?"
        self.starts += 1

    async def stop(self) -> None:
        return None

    async def end_offsets(
        self, partitions: list[TopicPartition]
    ) -> dict[TopicPartition, int]:
        if not self.starts:
            raise NodeNotReadyError("consumer was never started")
        return dict.fromkeys(partitions, self.log_end)


@pytest.fixture
def wired(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[int], Callable[[object], Awaitable[object]]]:
    """Return a builder: residual lag in, the kernel-prepared dispatcher out."""
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    monkeypatch.delenv("KAFKA_SECURITY_PROTOCOL", raising=False)
    monkeypatch.setattr("aiokafka.admin.AIOKafkaAdminClient", _FakeAdmin)
    monkeypatch.setattr("aiokafka.AIOKafkaConsumer", _FakeConsumer)
    monkeypatch.setattr(
        "omnibase_infra.event_bus.service_topic_manager.TopicProvisioner",
        lambda **_: object(),
    )

    def build(residual_lag: int) -> Callable[[object], Awaitable[object]]:
        monkeypatch.setattr(_FakeConsumer, "log_end", _COMMITTED + residual_lag)
        contract = discover_contracts_from_paths([_CONTRACT_PATH]).contracts[0]
        assert contract.handler_routing is not None
        prepared = _prepare_handler_wiring(
            contract=contract,
            entry=contract.handler_routing.handlers[0],
            dispatch_engine=None,
            resolver=ServiceHandlerResolver(),
            ownership_query=ServiceLocalHandlerOwnershipQuery(
                local_node_names=frozenset({contract.name})
            ),
            event_bus=None,
            container=None,
        )
        assert prepared.dispatcher is not None
        return cast("Callable[[object], Awaitable[object]]", prepared.dispatcher)

    return build


def _cutover() -> dict[str, object]:
    def binding(topic: str) -> ModelTopicSchemaBinding:
        return ModelTopicSchemaBinding(
            topic=topic,
            event_name="OMN21050_PROOF",
            schema_version=ModelSemVer(major=1, minor=0, patch=0),
        )

    command = ModelTopicMigrationCommand(
        correlation_id=uuid4(),
        contract=ModelTopicMigrationContract(
            contract_version=ModelSemVer(major=1, minor=0, patch=0),
            ticket="OMN-21050",
            old_binding=binding(_OLD_TOPIC),
            new_binding=binding("onex.evt.labproof.omn21050-new.v1"),
            old_consumer_group=_OLD_GROUP,
            new_consumer_group="local.labproof.omn21050-new.consume.v1",
            compatibility_window_hours=1,
            cutover_criteria=(EnumCutoverCriterion.OLD_TOPIC_DRAINED,),
            phase=EnumMigrationPhase.DUAL_READ,
        ),
        target_phase=EnumMigrationPhase.CUTOVER,
    )
    return {
        "payload": {
            "payload": command.model_dump(mode="json"),
            "event_type": "execute_topic_migration",
            "correlation_id": str(command.correlation_id),
        },
        "__bindings": {},
        "__debug_trace": {
            "topic": "onex.cmd.omnibase-infra.topic-migration-execute.v1",
            "correlation_id": str(command.correlation_id),
        },
    }


@pytest.mark.asyncio
async def test_drain_gate_as_wired_blocks_cutover_with_residual_lag(
    wired: Callable[[int], Callable[[object], Awaitable[object]]],
) -> None:
    """The refusal is the gate's verdict on observed lag, not a client crash."""
    dispatcher = wired(4)

    # Twice: the second delivery must not start the clients again.
    for _ in range(2):
        with pytest.raises(Exception) as refusal:
            await dispatcher(_cutover())
        assert "cutover blocked by drain-proof gate" in str(refusal.value)
        assert "4 un-consumed" in str(refusal.value)


@pytest.mark.asyncio
async def test_drain_gate_as_wired_allows_cutover_once_drained(
    wired: Callable[[int], Callable[[object], Awaitable[object]]],
) -> None:
    """Positive control: with no lag the same wiring emits the CUTOVER event."""
    result = await wired(0)(_cutover())

    events = [
        event
        for event in getattr(result, "output_events", ())
        if isinstance(event, ModelTopicMigrationLifecycleEvent)
    ]
    assert [event.phase for event in events] == [EnumMigrationPhase.CUTOVER]
    assert events[0].residual_lag == 0


@pytest.mark.asyncio
async def test_drain_gate_dependencies_wire_from_the_real_manifest(
    wired: Callable[[int], Callable[[object], Awaitable[object]]],
) -> None:
    """Boot wiring with the real dependency builder reports no failed contract."""
    report = await wire_from_manifest(
        discover_contracts_from_paths([_CONTRACT_PATH]),
        MessageDispatchEngine(),
        event_bus=_Bus(),
        environment="local",
    )

    assert report.total_failed == 0, report.model_dump()
    assert report.total_wired == 1

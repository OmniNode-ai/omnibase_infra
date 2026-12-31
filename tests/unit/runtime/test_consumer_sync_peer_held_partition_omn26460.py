# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A standby whose partition a live peer holds is not out of sync (OMN-26460).

**The incident.** On the dev lane the runtime container read ``unhealthy`` for
hours (docker FailingStreak 57, probe output ``runtime_unhealthy``) while every
``details.healthy`` entry of ``/health`` was true. The recorded payload
(``fixtures/omn26460_dev_peer_held_partition.json``) has one cause: the monitor
verdict ``consumer_sync`` was CRITICAL, and ``fold_runtime_verdict_into_status``
turns a CRITICAL verdict into the top-level ``status=unhealthy`` the container
healthcheck fails on.

The dev runtime shares the consumer groups of the projection nodes a dev-member
host also runs (same ``KAFKA_INSTANCE_ID``, ``docker-compose.dev-projection-member.yml``).
The broker gave that peer the partition, so the dev runtime's member holds
nothing, and OMN-22291's group-backlog measure read the peer's backlog as "nobody
is taking these records". The records are the peer's to drain; its own health
surface reports whether it does. An Empty group, or a probe that cannot answer,
still reads as the outage.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pytest

from omnibase_infra.event_bus.consumer_rejoin_policy import ModelConsumerRejoinPolicy
from omnibase_infra.event_bus.consumer_rejoin_supervisor import (
    ConsumerRejoinSupervisor,
)
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.handler_consumer_coordinator_rejoin.handler import (
    HandlerConsumerCoordinatorRejoin,
)
from omnibase_infra.handlers.kafka_group_peer import (
    group_peer_holds_partition,
)
from omnibase_infra.models.health.enum_consumer_stall_reason import (
    EnumConsumerStallReason,
)
from omnibase_infra.protocols.protocol_rejoinable_consumer import (
    ProtocolRejoinableConsumer,
)
from omnibase_infra.runtime.health.runtime_health_block import (
    fold_runtime_verdict_into_status,
)
from tests.helpers.consumer_attach_caller_args import monitor_dimension
from tests.unit.event_bus.test_consumer_rejoin_on_coordinator_loss import (
    FakeClock,
    FakeConsumer,
)

pytestmark = pytest.mark.unit

FIXTURE = (
    pathlib.Path(__file__).parent / "fixtures" / "omn26460_dev_peer_held_partition.json"
)
RECORDED: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
GROUP: dict[str, Any] = RECORDED["group"]
TOPIC: str = GROUP["topic"]

POLICY = ModelConsumerRejoinPolicy(
    stall_seconds=120.0,
    required_consecutive_stalls=3,
    rejoin_cooldown_seconds=300.0,
    sync_unready_seconds=600.0,
)
PEER_COMMITTED = 82_426


class _SyncSource:
    def __init__(self, supervisor: ConsumerRejoinSupervisor) -> None:
        self._supervisor = supervisor

    def consumer_sync_statuses(self) -> tuple[Any, ...]:
        return (self._supervisor.sync_status(),)


def _standby() -> FakeConsumer:
    """The dev member: no assignment, the group's committed offset behind the end."""
    return FakeConsumer(
        member_id="dev-runtime",
        position=PEER_COMMITTED,
        end_offsets=(PEER_COMMITTED + GROUP["backlog_records"],),
        wedged=True,
        assigned=False,
        topic_partitions=(0,),
        group_committed=PEER_COMMITTED,
    )


def _supervisor(clock: FakeClock, peer: Any) -> ConsumerRejoinSupervisor:
    async def _recreate() -> ProtocolRejoinableConsumer:
        return _standby()

    return ConsumerRejoinSupervisor(
        coordinator_handler=HandlerConsumerCoordinatorRejoin(),
        topic=TOPIC,
        group_id=GROUP["consumer_group"],
        policy=POLICY,
        poll_timeout_ms=5_000,
        recreate_consumer=_recreate,
        clock=clock,
        peer_holds_assignment=peer,
    )


async def _run(peer: Any, *, seconds: float = 2_000.0) -> ConsumerRejoinSupervisor:
    clock = FakeClock()
    supervisor = _supervisor(clock, peer)
    consumer: ProtocolRejoinableConsumer = _standby()
    elapsed = 0.0
    while elapsed < seconds:
        clock.advance(50.0)
        elapsed += 50.0
        consumer = (await supervisor.next_batch(consumer)).consumer
    return supervisor


def test_recorded_payload_reads_unhealthy_with_every_detail_healthy() -> None:
    """The incident's own shape: healthy details, CRITICAL verdict, status unhealthy."""
    assert RECORDED["details_healthy"] is True
    assert RECORDED["details_degraded"] is False
    assert (
        fold_runtime_verdict_into_status("healthy", RECORDED["runtime_health_status"])
        == "unhealthy"
    )
    assert RECORDED["payload_status"] == "unhealthy"


@pytest.mark.asyncio
async def test_standby_with_live_peer_holding_the_partition_is_in_sync() -> None:
    async def peer_holds(_topic: str, _group: str) -> bool:
        return True

    supervisor = await _run(peer_holds)
    status, detail = await monitor_dimension(_SyncSource(supervisor), "consumer_sync")
    assert status == "HEALTHY", detail
    assert supervisor.sync_status().stalled_seconds == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["absent", "no_holder", "probe_raises"])
async def test_backlog_with_no_live_holder_is_still_the_outage(peer: str) -> None:
    """Control: the waiting records with nobody taking them stay CRITICAL."""

    async def no_holder(_topic: str, _group: str) -> bool:
        return False

    async def probe_raises(_topic: str, _group: str) -> bool:
        raise ConnectionError("coordinator unreachable")

    probe = {"absent": None, "no_holder": no_holder, "probe_raises": probe_raises}[peer]
    supervisor = await _run(probe)
    status, detail = await monitor_dimension(_SyncSource(supervisor), "consumer_sync")
    assert status == "CRITICAL", detail
    assert supervisor.sync_status().reason in {
        EnumConsumerStallReason.STALLED_NO_ASSIGNMENT,
        EnumConsumerStallReason.NOT_STALLED_WITHIN_COOLDOWN,
    }


class _FakeAdmin:
    """The describe-group answer the broker gave in the recorded incident."""

    def __init__(self, members: list[tuple[str, bytes]]) -> None:
        self._members = members

    def __call__(self, **_kwargs: object) -> _FakeAdmin:
        return self

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def describe_consumer_groups(self, group_ids: list[str]) -> list[Any]:
        rows = [(m, "aiokafka", "host", b"", a) for m, a in self._members]
        group = (0, group_ids[0], "Stable", "consumer", "roundrobin", rows)

        class _Response:
            groups = [group]

        return [_Response()]


async def _holds(
    members: list[tuple[str, bytes]], monkeypatch: pytest.MonkeyPatch
) -> bool:
    monkeypatch.setattr(
        "omnibase_infra.handlers.kafka_group_peer.AIOKafkaAdminClient",
        _FakeAdmin(members),
    )
    config = ModelKafkaEventBusConfig(
        bootstrap_servers="broker.invalid:9092", environment="local"
    )
    return await group_peer_holds_partition(config, TOPIC, GROUP["consumer_group"])


@pytest.mark.asyncio
async def test_peer_probe_reads_the_recorded_member_assignments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    members = [
        (str(m["member_id"]), bytes.fromhex(m["assignment_hex"]))
        for m in GROUP["members"]
    ]
    assert await _holds(members, monkeypatch) is True

    # Control: the same group with every assignment empty has no holder.
    empty = bytes.fromhex(GROUP["members"][1]["assignment_hex"])
    assert await _holds([(m, empty) for m, _ in members], monkeypatch) is False

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-17427 (L4): a transport built with ``group=None`` consumes without joining a group.

A reply consumer that subscribes under a fresh consumer group pays the broker's initial
rebalance delay on every connection: 4.3 s of the first work-ledger query, measured on the
dev bus on 2026-12-08, against 0.17 s for a consumer that joins no group. The contract
pinned here: no group id reaches the client, the starting position of every assigned
partition is resolved before ``start`` returns (so a publish after ``start`` cannot race
it), no priming fetch is made, and an offset commit is refused because there is no group
to commit to.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from omnibase_infra.event_bus import kafka_transport
from omnibase_infra.event_bus.kafka_transport import KafkaTransport
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.topics.topic_namespace import TOPIC_NAMESPACE_ENV_VAR

pytestmark = [pytest.mark.unit]

TOPIC = "onex.evt.omnimarket.work-ledger-query-completed.v1"


class _Consumer:
    instances: list[_Consumer] = []

    def __init__(self, *topics: str, **kwargs: object) -> None:
        self.topics = topics
        self.kwargs = kwargs
        self.getmany_calls = 0
        self.positions: list[object] = []
        _Consumer.instances.append(self)

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def assignment(self) -> set[str]:
        return {"tp-0", "tp-1"}

    async def position(self, partition: object) -> int:
        self.positions.append(partition)
        return 0

    async def getmany(self, **_kwargs: object) -> dict[object, list[object]]:
        self.getmany_calls += 1
        return {}


class _Producer:
    def __init__(self, **_kwargs: object) -> None:
        pass

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


@pytest.fixture
def consumer_class(monkeypatch: pytest.MonkeyPatch) -> type[_Consumer]:
    monkeypatch.delenv(TOPIC_NAMESPACE_ENV_VAR, raising=False)
    _Consumer.instances = []
    monkeypatch.setattr(kafka_transport, "AIOKafkaConsumer", _Consumer)
    monkeypatch.setattr(kafka_transport, "AIOKafkaProducer", _Producer)
    return _Consumer


def _transport() -> KafkaTransport:
    return KafkaTransport(
        config=ModelKafkaEventBusConfig(bootstrap_servers="localhost:9092"),
        group=None,
        topics=(TOPIC,),
        auto_offset_reset="latest",
    )


async def test_groupless_start_passes_no_group_and_resolves_positions_without_a_fetch(
    consumer_class: type[_Consumer],
) -> None:
    transport = _transport()
    await transport.start()
    (consumer,) = consumer_class.instances
    assert consumer.kwargs["group_id"] is None
    assert sorted(consumer.positions) == ["tp-0", "tp-1"]
    assert consumer.getmany_calls == 0
    await transport.close()


async def test_groupless_commit_is_refused(consumer_class: type[_Consumer]) -> None:
    transport = _transport()
    await transport.start()
    message = SimpleNamespace(topic=TOPIC, partition=0, offset=3)
    with pytest.raises(RuntimeError, match="no consumer group"):
        await transport.commit(message)
    await transport.close()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20646: a consumer whose long group name was cut per topic is still found.

A base longer than Kafka's limit is cut by the event bus to
``<front>_<8 hex>.__t.<topic>``, so both the front and the hash differ per
topic. Every name here comes from the bus's own builder, never by hand.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from omnibase_core.event_bus.util_consumer_group import (
    KAFKA_CONSUMER_GROUP_MAX_LENGTH,
    TOPIC_SCOPE_INFIX,
)
from omnibase_infra.backends import backend_probe
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.utils import compute_consumer_group_id

pytestmark = pytest.mark.unit

_BROKER = "broker.invalid:19092"
# Nine topics of different lengths, the command topic first.
_TOPICS = (
    "synthetic.cmd.chain-request.v1",
    "synthetic.cmd.invocation.v1",
    "synthetic.evt.routing-decision.v1",
    "synthetic.evt.routing-decision-failed.v1",
    "synthetic.evt.inference-response.v1",
    "synthetic.evt.inference-response-failed.v1",
    "synthetic.evt.quality-gate-result.v1",
    "synthetic.evt.quality-gate-result-failed.v1",
    "synthetic.evt.agent-task-lifecycle.v1",
)
_COMMAND = _TOPICS[0]


def _base(*, lead: str) -> str:
    """A base built from an identity of about 300 characters."""
    return compute_consumer_group_id(
        ModelNodeIdentity(
            env="local",
            service="runtime_config",
            node_name=f"{lead}-" + "node_delegation_orchestrator-" * 10,
            version="v1",
        )
    )


def _group(base: str, topic: str) -> str:
    """The group id the event bus gives ``base`` on ``topic``."""
    return EventBusKafka()._resolve_effective_group_id(
        base, topic, uuid4(), (topic, base)
    )


_LEAD = "node_delegate_skill_orchestrator" + "-shared" * 12
_LONG_A = _base(lead=_LEAD + "-alpha")
_LONG_B = _base(lead=_LEAD + "-bravo")


class _Admin:
    """aiokafka admin fake: lists the given groups, all Stable."""

    listed: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        pass

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def describe_cluster(self) -> dict[str, Any]:
        return {"brokers": [{"node_id": 1}]}

    async def _send_request(
        self, request: Any, node_id: int | None = None
    ) -> SimpleNamespace:
        return SimpleNamespace(
            error_code=0,
            groups=[(group_id, "consumer", "Stable", {}) for group_id in self.listed],
        )

    async def describe_consumer_groups(
        self, group_ids: list[str]
    ) -> list[SimpleNamespace]:
        (group_id,) = group_ids
        return [SimpleNamespace(groups=[(0, group_id, "Stable", "consumer", "", [])])]


@pytest.fixture(autouse=True)
def admin(monkeypatch: pytest.MonkeyPatch) -> type[_Admin]:
    import aiokafka.admin

    for name in (
        "KAFKA_SECURITY_PROTOCOL",
        "KAFKA_SASL_MECHANISM",
        "KAFKA_SASL_USERNAME",
        "KAFKA_SASL_PASSWORD",
        "KAFKA_INSTANCE_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    _Admin.listed = []
    monkeypatch.setattr(aiokafka.admin, "AIOKafkaAdminClient", _Admin)
    return _Admin


def _ask() -> tuple[str, ...]:
    return backend_probe.live_chain_consumer_groups(
        command_topic=_COMMAND, subscribe_topics=_TOPICS, bootstrap_servers=_BROKER
    )


def test_bus_cuts_the_long_base_differently_per_topic() -> None:
    names = [_group(_LONG_A, topic) for topic in _TOPICS]
    assert {len(name) for name in names} == {KAFKA_CONSUMER_GROUP_MAX_LENGTH}
    assert len({name.partition(TOPIC_SCOPE_INFIX)[0] for name in names}) == 9


def test_nine_cut_names_are_one_consumer(admin: type[_Admin]) -> None:
    admin.listed = [_group(_LONG_A, topic) for topic in _TOPICS]
    assert _ask() == (_group(_LONG_A, _COMMAND),)


@pytest.mark.parametrize("missing", _TOPICS)
def test_eight_of_nine_cut_names_refuse(admin: type[_Admin], missing: str) -> None:
    admin.listed = [_group(_LONG_A, topic) for topic in _TOPICS if topic != missing]
    assert _ask() == ()


def test_two_long_bases_sharing_a_start_are_not_mixed(admin: type[_Admin]) -> None:
    assert _LONG_A[:100] == _LONG_B[:100]
    assert _LONG_A != _LONG_B
    admin.listed = [_group(_LONG_A, topic) for topic in _TOPICS[:5]]
    admin.listed += [_group(_LONG_B, topic) for topic in _TOPICS[5:]]
    assert _ask() == ()


def test_partial_listener_beside_the_full_consumer_is_not_returned(
    admin: type[_Admin],
) -> None:
    admin.listed = [_group(_LONG_A, topic) for topic in _TOPICS]
    admin.listed += [_group(_LONG_B, topic) for topic in _TOPICS[:3]]
    assert _ask() == (_group(_LONG_A, _COMMAND),)


def test_short_names_of_another_length_are_not_a_cut_family(
    admin: type[_Admin],
) -> None:
    """A hex-looking tail on a name under the limit is part of the name."""
    admin.listed = [
        f"local.svc.node_{index:08x}{TOPIC_SCOPE_INFIX}{topic}"
        for index, topic in enumerate(_TOPICS)
    ]
    assert _ask() == ()


def test_uncut_base_is_unchanged(admin: type[_Admin]) -> None:
    short = "local.runtime_config.short-node.consume.v1"
    admin.listed = [_group(short, topic) for topic in _TOPICS]
    assert _ask() == (short + TOPIC_SCOPE_INFIX + _COMMAND,)

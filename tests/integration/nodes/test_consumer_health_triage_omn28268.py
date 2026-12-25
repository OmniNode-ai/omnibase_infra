# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The triage's graduated response sends no restart command (OMN-28268).

Nothing subscribed to the restart command, so it is neither declared by the node
nor provisioned on the broker, and three occurrences of one incident end with a
person: a Slack warning, a repeated notice, then a ticket.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

import omnibase_infra
from omnibase_infra.models.health.enum_consumer_health_event_type import (
    EnumConsumerHealthEventType,
)
from omnibase_infra.models.health.enum_consumer_health_severity import (
    EnumConsumerHealthSeverity,
)
from omnibase_infra.models.health.model_consumer_health_event import (
    ModelConsumerHealthEvent,
)
from omnibase_infra.nodes.node_consumer_health_triage_effect.handlers.handler_consumer_health_triage import (
    HandlerConsumerHealthTriage,
)
from omnibase_infra.topics.platform_topic_suffixes import ALL_PROVISIONED_SUFFIXES

pytestmark = pytest.mark.integration

CONTRACT = (
    Path(omnibase_infra.__file__).parent
    / "nodes/node_consumer_health_triage_effect/contract.yaml"
)


def _pool_counting_up() -> MagicMock:
    """A pool whose upsert counts one more occurrence of the incident each time."""
    seen = {"count": 0}

    async def fetchrow(*_: object) -> dict[str, object]:
        seen["count"] += 1
        return {"occurrence_count": seen["count"], "incident_state": "open"}

    conn = AsyncMock()
    conn.fetchrow = fetchrow
    pool = MagicMock()
    pool.acquire = MagicMock(
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=conn), __aexit__=AsyncMock()
        )
    )
    return pool


def test_no_restart_command_is_declared_or_provisioned() -> None:
    bus = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["event_bus"]
    declared = [*bus.get("publish_topics", []), *bus.get("subscribe_topics", [])]

    assert declared
    assert not [topic for topic in declared if "consumer-restart" in topic]
    assert not [
        topic for topic in ALL_PROVISIONED_SUFFIXES if "consumer-restart" in topic
    ]


async def test_three_occurrences_end_with_a_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENABLE_CONSUMER_HEALTH_TRIAGE", "true")
    monkeypatch.setenv("ENABLE_CONSUMER_AUTO_RESTART", "true")
    slack, ticket = AsyncMock(), AsyncMock()
    handler = HandlerConsumerHealthTriage(
        db_pool=_pool_counting_up(), slack_handler=slack, linear_handler=ticket
    )
    event = ModelConsumerHealthEvent.create(
        consumer_identity="test-consumer",
        consumer_group="test-group",
        topic="test-topic",
        event_type=EnumConsumerHealthEventType.HEARTBEAT_FAILURE,
        severity=EnumConsumerHealthSeverity.ERROR,
    )

    actions = [(await handler.handle(event)).action for _ in range(3)]

    assert actions == ["slack_warning", "slack_repeated", "linear_ticket"]
    assert slack.await_count == 2
    ticket.assert_awaited_once()

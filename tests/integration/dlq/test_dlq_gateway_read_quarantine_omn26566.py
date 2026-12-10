# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26566 -- a failed gateway read dead letter is replayed once, then quarantined.

Measured on the h201 dev runtime 2026-12-05: dead-lettered
``github-repo-gateway-read-requested`` dispatches were replayed, each replay a
slow read that failed again and wrote a fresh dead letter with a replay count
of zero, so the per-record cap never tripped and the reads held the loop.

This drives the real ``HandlerDlqReplay`` drain loop, the real engine config and
the contract-declared replay policy over an in-memory scratch bus (an in-memory
consumer, replay producer and quarantine producer). It needs no broker and never
skips. The assertions are on what reached each side of the bus: four copies of
one correlation reach the replay producer once and the quarantine producer
three times, each reason naming OMN-26566. A ``consumer_error`` dead letter on
another topic in the same drain is the positive control: it is replayed, so a
handler that quarantined everything would fail here.

Ticket: OMN-26566
Evidence-Ticket: OMN-26566
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from omnibase_infra.enums import EnumDlqFailureClass
from omnibase_infra.nodes.node_dlq_replay_effect.engine_dlq_replay import (
    ModelDlqReplayEngineConfig,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_dlq_message import (
    ModelDlqMessage,
)
from omnibase_infra.nodes.node_dlq_replay_effect.replay_policy import (
    load_replay_policy,
)
from tests.unit.nodes.node_dlq_replay_effect.test_handler_dlq_replay import _handler

pytestmark = pytest.mark.integration

# onex-topic-allow: quotes the live topics whose dead letters were measured
_READ_TOPIC = "onex.cmd.omnimarket.github-repo-gateway-read-requested.v1"
_OTHER_TOPIC = "onex.cmd.omnimarket.dod-verify-start.v1"
_DLQ_TOPIC = "onex.dlq.omnibase-infra.commands.v1"  # onex-topic-allow: live DLQ
_CORRELATION = UUID("2590d878-2d28-4784-ab87-c31c21fc3977")


def _config() -> ModelDlqReplayEngineConfig:
    return ModelDlqReplayEngineConfig(
        bootstrap_servers="localhost:9092",
        dlq_topic=_DLQ_TOPIC,
        max_replay_count=5,
    )


def _dead_letter(*, topic: str, offset: int, correlation: UUID) -> ModelDlqMessage:
    return ModelDlqMessage.from_kafka_message(
        {
            "original_topic": topic,
            "original_message": {"value": "{}", "offset": offset},
            "failure_reason": "gateway read timed out",
            "failure_timestamp": "2026-12-05T10:00:00Z",
            "correlation_id": str(correlation),
            "retry_count": 0,
            "error_type": "TimeoutError",
            "failure_class": EnumDlqFailureClass.CONSUMER_ERROR.value,
        },
        dlq_offset=offset,
        dlq_partition=0,
    )


async def test_gateway_read_dead_letters_replay_once_then_quarantine() -> None:
    policy = load_replay_policy()
    assert _READ_TOPIC in policy.read_request_topics
    assert policy.read_request_max_replays == 1
    reads = [
        _dead_letter(topic=_READ_TOPIC, offset=o, correlation=_CORRELATION)
        for o in (10, 11, 12, 13)
    ]
    other = _dead_letter(topic=_OTHER_TOPIC, offset=14, correlation=uuid4())
    handler, _consumer, producer, quarantine = _handler([*reads, other], _config())

    result = await handler.run()

    assert result.completed == 2
    assert result.quarantined == 3
    # Replay side of the bus: one gateway read and the positive control.
    assert sorted(t for t, _c in producer.replayed) == sorted(
        [_READ_TOPIC, _OTHER_TOPIC]
    )
    # Quarantine side of the bus: the other three copies, named by ticket.
    assert len(quarantine.quarantined) == 3
    assert all("OMN-26566" in reason for _m, reason, _p in quarantine.quarantined)

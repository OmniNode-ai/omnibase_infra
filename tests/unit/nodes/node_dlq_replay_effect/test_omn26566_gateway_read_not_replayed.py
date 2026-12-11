# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26566: a failed gateway read is not replayed; the caller re-asks.

Measured on the h201 dev runtime 2026-12-05: dead-lettered
``github-repo-gateway-read-requested`` dispatches were replayed, each replay a
slow read that failed again and wrote a fresh dead letter with a replay count
of zero, so the per-record cap never tripped. The reads held the runtime's
loop and the workflow routes answered gateway timeouts (checks C15 C16 C28 C29
C30 read NOT_MEASURED). A read is idempotent and its requester retries it, so
the replay policy declares the topic in ``read_request_topics`` and its dead
letters are quarantined by name instead.
"""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from omnibase_infra.enums import EnumDlqFailureClass
from omnibase_infra.nodes.node_dlq_replay_effect.engine_dlq_replay import (
    ModelDlqReplayEngineConfig,
    should_replay,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_dlq_message import (
    ModelDlqMessage,
)
from omnibase_infra.nodes.node_dlq_replay_effect.replay_policy import (
    load_replay_policy,
)
from tests.unit.nodes.node_dlq_replay_effect.test_handler_dlq_replay import _handler

pytestmark = pytest.mark.unit

# onex-topic-allow: quotes the live topic whose dead letters were measured
_READ_TOPIC = "onex.cmd.omnimarket.github-repo-gateway-read-requested.v1"
_OTHER_TOPIC = "onex.cmd.omnimarket.dod-verify-start.v1"  # onex-topic-allow: live
_DLQ_TOPIC = "onex.dlq.omnibase-infra.commands.v1"  # onex-topic-allow: live DLQ
_CORRELATION = UUID("2590d878-2d28-4784-ab87-c31c21fc3977")


def _config(**overrides: int) -> ModelDlqReplayEngineConfig:
    return ModelDlqReplayEngineConfig(
        bootstrap_servers="localhost:9092",
        dlq_topic=_DLQ_TOPIC,
        max_replay_count=5,
        **overrides,
    )


def _dead_letter(
    topic: str, *, offset: int = 1, retry_count: int = 0, same_lineage: bool = False
) -> ModelDlqMessage:
    envelope: dict[str, object] = {
        "original_topic": topic,
        "original_message": {"value": "{}", "offset": offset},
        "failure_reason": "gateway read timed out",
        "failure_timestamp": "2026-12-05T10:00:00Z",
        "correlation_id": str(_CORRELATION if same_lineage else uuid4()),
        "retry_count": retry_count,
        "error_type": "TimeoutError",
        "failure_class": EnumDlqFailureClass.CONSUMER_ERROR.value,
    }
    return ModelDlqMessage.from_kafka_message(
        envelope, dlq_offset=offset, dlq_partition=0
    )


def test_contract_declares_the_gateway_read_bound() -> None:
    policy = load_replay_policy()
    assert _READ_TOPIC in policy.read_request_topics
    assert policy.read_request_max_replays == 1


def test_spent_gateway_read_is_quarantined_by_name() -> None:
    eligible, reason = should_replay(
        _dead_letter(_READ_TOPIC, retry_count=1), _config()
    )
    assert eligible is False
    assert _READ_TOPIC in reason
    assert "OMN-26566" in reason


def test_other_topics_are_still_replayed() -> None:
    """Positive control: only the declared read topics are bounded this way."""
    eligible, reason = should_replay(
        _dead_letter(_OTHER_TOPIC, retry_count=1), _config()
    )
    assert eligible is True, reason


async def test_copies_with_fresh_counts_share_one_replay() -> None:
    """Each failed replay writes a NEW dead letter with retry_count 0."""
    copies = [
        _dead_letter(_READ_TOPIC, offset=offset, same_lineage=True)
        for offset in (10, 11, 12, 13)
    ]
    assert {c.retry_count for c in copies} == {0}
    handler, _consumer, producer, quarantine = _handler(copies, _config())

    result = await handler.run()

    assert result.completed == 1
    assert result.quarantined == 3
    assert len(producer.replayed) == 1
    assert all("OMN-26566" in reason for _m, reason, _p in quarantine.quarantined)

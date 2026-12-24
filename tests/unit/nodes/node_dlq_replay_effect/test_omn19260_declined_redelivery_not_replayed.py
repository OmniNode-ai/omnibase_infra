# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260: a replay is a second run, so a declined redelivery is not replayed.

A record whose redelivery bound was used up is different: its node is safe to run
again, so the replay engine may still try it.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from omnibase_infra.enums.enum_dlq_failure_class import EnumDlqFailureClass
from omnibase_infra.nodes.node_dlq_replay_effect.engine_dlq_replay import (
    ModelDlqReplayEngineConfig,
    should_replay,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_dlq_message import (
    ModelDlqMessage,
)

pytestmark = pytest.mark.unit

_DLQ = "test-dlq-commands"


@pytest.mark.parametrize(
    ("failure_class", "replayed"),
    [
        (EnumDlqFailureClass.REDELIVERY_DECLINED, False),
        (EnumDlqFailureClass.FAILED_DELIVERY_EXHAUSTED, True),
    ],
)
def test_only_a_repeat_safe_record_is_replayed(
    failure_class: EnumDlqFailureClass, replayed: bool
) -> None:
    message = ModelDlqMessage.from_kafka_message(
        {
            "original_topic": "test-commands",
            "original_message": {"value": "{}", "offset": 7},
            "failure_reason": "the handler was cancelled",
            "failure_timestamp": "2026-12-24T04:00:00Z",
            "correlation_id": str(uuid4()),
            "retry_count": 0,
            "error_type": "DispatchCancelledError",
            "failure_class": failure_class.value,
        },
        dlq_offset=3,
        dlq_partition=0,
    )
    config = ModelDlqReplayEngineConfig(
        bootstrap_servers="localhost:9092", dlq_topic=_DLQ, max_replay_count=5
    )
    eligible, reason = should_replay(message, config)
    assert eligible is replayed, reason

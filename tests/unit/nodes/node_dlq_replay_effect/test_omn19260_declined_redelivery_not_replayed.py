# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19260: a replay is a further run, so a record whose bound is spent stays put.

A declined redelivery must not run a second time. A record that used up its
delivery limit must not run again either: a replay restarts the count, so the
limit would bound nothing, and a node that declares nothing is not known to be
safe to repeat. The stop test on a lab cluster saw such a record replayed and
run again seconds after it was dead-lettered.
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
    "failure_class",
    [
        EnumDlqFailureClass.REDELIVERY_DECLINED,
        EnumDlqFailureClass.FAILED_DELIVERY_EXHAUSTED,
    ],
)
def test_a_record_the_bus_gave_up_on_is_not_replayed(
    failure_class: EnumDlqFailureClass,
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
    assert eligible is False, reason
    assert failure_class.value in reason

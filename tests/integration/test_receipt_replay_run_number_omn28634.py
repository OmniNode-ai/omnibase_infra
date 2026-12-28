# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28634: a rendered receipt file, replayed through the real Kafka replay handler.

The receipt is read from a file in the shape the gateway renders it for a run
whose number the caller chose. Only the broker consumer is in memory.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from omnibase_infra.verification.workflow_receipt import (
    ModelWorkflowReceiptReplayInput,
    replay_and_diff,
)
from omnibase_infra.verification.workflow_receipt.receipt_hash import (
    sha256_of,
    terminal_event_payload,
)
from omnibase_infra.verification.workflow_receipt.wire_shape import (
    DELEGATION_FAILED_TOPIC,
)
from tests.unit.verification.workflow_receipt._fake_replay_consumer import (
    FakeReplayConsumer,
)

pytestmark = pytest.mark.integration


async def test_receipt_file_with_run_number_replays_the_run(
    tmp_path: Path,
) -> None:
    chosen, run = uuid.uuid4(), uuid.uuid4()
    receipt_file = tmp_path / "workflow_receipt.json"
    receipt_file.write_text(
        json.dumps(
            {
                "workflow_id": str(uuid.uuid4()),
                "correlation_id": str(chosen),
                "run_correlation_id": str(run),
                "status": "failed",
                "terminal_model_used": "model-a",
                "terminal_total_tokens": 7,
                "terminal_latency_ms": 9,
                "projection_row_hash": "0" * 64,
                "terminal_event_hash": sha256_of(
                    terminal_event_payload(
                        correlation_id=str(run),
                        status="failed",
                        terminal_model_used="model-a",
                        terminal_total_tokens=7,
                        terminal_latency_ms=9,
                    )
                ),
            }
        ),
        encoding="utf-8",
    )
    message = json.dumps(
        {
            "correlation_id": str(run),
            "payload": {"model_used": "model-a", "total_tokens": 7, "latency_ms": 9},
        }
    ).encode("utf-8")

    result = await replay_and_diff(
        ModelWorkflowReceiptReplayInput.model_validate_json(receipt_file.read_bytes()),
        target_cluster_bootstrap="isolated-redpanda:9092",
        target_consumer_group="omn-28634-replay",
        consumer_factory=lambda _command: FakeReplayConsumer(
            {DELEGATION_FAILED_TOPIC: [message]}
        ),
    )

    assert result.verdict == "PASS"
    assert result.correlation_id == chosen

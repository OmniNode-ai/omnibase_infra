# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28634: the receipt replay looks a run up by the run's own number.

A receipt answers ``correlation_id`` with the number the caller knows. When the
caller chose that number, the receipt also carries ``run_correlation_id``, the
number the terminal event and ``terminal_event_hash`` use. Without the field,
``correlation_id`` is both.
"""

from __future__ import annotations

import json
import uuid

import pytest

from omnibase_infra.verification.workflow_receipt import (
    ModelWorkflowReceiptReplayInput,
    ModelWorkflowReceiptReplayResult,
    replay_and_diff,
)
from omnibase_infra.verification.workflow_receipt.receipt_hash import (
    sha256_of,
    terminal_event_payload,
)
from omnibase_infra.verification.workflow_receipt.wire_shape import (
    DELEGATION_COMPLETED_TOPIC,
)
from tests.unit.verification.workflow_receipt._fake_replay_consumer import (
    FakeReplayConsumer,
)

pytestmark = pytest.mark.unit

_SENT = uuid.UUID("11111111-1111-4111-8111-111111111111")
_RUN = uuid.UUID("22222222-2222-4222-8222-222222222222")


def _receipt_json(
    *, hashed_number: uuid.UUID, run_correlation_id: uuid.UUID | None
) -> str:
    answer: dict[str, object] = {
        "workflow_id": str(uuid.uuid4()),
        "correlation_id": str(_SENT),
        "status": "completed",
        "terminal_model_used": "model-a",
        "terminal_total_tokens": 456,
        "terminal_latency_ms": 1234,
        "projection_row_hash": "0" * 64,
        "terminal_event_hash": sha256_of(
            terminal_event_payload(
                correlation_id=str(hashed_number),
                status="completed",
                terminal_model_used="model-a",
                terminal_total_tokens=456,
                terminal_latency_ms=1234,
            )
        ),
    }
    if run_correlation_id is not None:
        answer["run_correlation_id"] = str(run_correlation_id)
    return json.dumps(answer)


async def _replay(
    receipt_json: str, *, event_number: uuid.UUID
) -> ModelWorkflowReceiptReplayResult:
    message = json.dumps(
        {
            "correlation_id": str(event_number),
            "payload": {
                "model_used": "model-a",
                "total_tokens": 456,
                "latency_ms": 1234,
            },
        }
    ).encode("utf-8")
    return await replay_and_diff(
        ModelWorkflowReceiptReplayInput.model_validate_json(receipt_json),
        target_cluster_bootstrap="isolated-redpanda:9092",
        target_consumer_group="omn-28634-replay",
        consumer_factory=lambda _command: FakeReplayConsumer(
            {DELEGATION_COMPLETED_TOPIC: [message]}
        ),
    )


async def test_carried_run_number_finds_the_run() -> None:
    result = await _replay(
        _receipt_json(hashed_number=_RUN, run_correlation_id=_RUN), event_number=_RUN
    )

    assert result.verdict == "PASS"
    assert result.correlation_id == _SENT


async def test_without_the_field_the_sent_number_finds_the_run() -> None:
    result = await _replay(
        _receipt_json(hashed_number=_SENT, run_correlation_id=None), event_number=_SENT
    )

    assert result.verdict == "PASS"


async def test_carried_run_number_is_not_replaced_by_the_sent_number() -> None:
    result = await _replay(
        _receipt_json(hashed_number=_RUN, run_correlation_id=_RUN), event_number=_SENT
    )

    assert result.verdict == "FAIL"
    assert result.diagnostics[0].field == "correlation_id"
    assert result.diagnostics[0].receipt_value == str(_RUN)

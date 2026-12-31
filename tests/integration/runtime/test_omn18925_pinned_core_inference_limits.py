# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18925 AC59 in this repository's environment: the core it pins.

The delegation wire models live in omnibase_core, so what this repository can
put on the bus and read off it is decided by the core tag it pins. These tests
send the two records through the event envelope as JSON, and fail on a pin
whose core requires an output limit, caps the call time at 600 seconds or drops
the streamed_nothing field.
"""

from __future__ import annotations

import math
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from omnibase_core.models.delegation.wire import (
    ModelInferenceIntent,
    ModelInferenceResponseData,
)
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope

pytestmark = pytest.mark.integration


def _intent(**overrides: Any) -> ModelInferenceIntent:
    fields: dict[str, Any] = {
        "base_url": "https://provider.example/v1/chat/completions",
        "model": "example/model",
        "system_prompt": "s",
        "prompt": "p",
        "correlation_id": uuid4(),
    }
    fields.update(overrides)
    return ModelInferenceIntent.model_validate(fields)


def _over_the_wire(payload: ModelInferenceIntent) -> dict[str, Any]:
    envelope: ModelEventEnvelope[ModelInferenceIntent] = ModelEventEnvelope(
        payload=payload
    )
    wire = ModelEventEnvelope[dict[str, Any]].model_validate_json(
        envelope.model_dump_json()
    )
    return wire.payload


def test_an_intent_naming_no_output_limit_puts_none_on_the_wire() -> None:
    sent = _over_the_wire(_intent())

    assert "max_tokens" not in sent
    assert ModelInferenceIntent.model_validate(sent).max_tokens is None


def test_a_named_output_limit_and_a_long_call_time_are_kept() -> None:
    sent = _over_the_wire(_intent(max_tokens=2048, timeout_seconds=3600.0))

    received = ModelInferenceIntent.model_validate(sent)
    assert received.max_tokens == 2048
    assert received.timeout_seconds == 3600.0


@pytest.mark.parametrize("seconds", [0.999, math.inf, math.nan])
def test_a_call_time_that_is_not_a_finite_second_or_more_is_refused(
    seconds: float,
) -> None:
    with pytest.raises(ValidationError):
        _intent(timeout_seconds=seconds)


def test_a_success_can_say_its_model_sent_nothing_in_parts() -> None:
    response = ModelInferenceResponseData(
        correlation_id=uuid4(),
        content="ok",
        model_used="example/model",
        streamed_nothing=True,
    )

    received = ModelInferenceResponseData.model_validate_json(
        response.model_dump_json()
    )
    assert received.streamed_nothing is True
    assert received.model_used == "example/model"
    assert received.error_message == ""

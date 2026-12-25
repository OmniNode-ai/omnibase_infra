# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Recorded delegation-completed dead letter keeps its token counts (OMN-27931).

Runs the dead-letter text redaction on the recorded payload serialized as the
JSON text a dead-letter body carries, then reads the result back as JSON: the
three count fields survive, and a credential placed beside them does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_infra.utils.util_dlq_credential_redaction import (
    redact_credential_fields_in_text,
)

pytestmark = pytest.mark.integration

_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "unit"
    / "utils"
    / "fixtures"
    / "delegation_completed_payload_recorded.json"
)
_COUNT_FIELDS = (
    "cumulative_input_tokens",
    "cumulative_output_tokens",
    "tokens_to_compliance",
)
_SENTINEL = "sentinel-credential-value-not-real"


def _payload() -> dict[str, object]:
    recorded = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return dict(recorded["payload"])


def test_recorded_dead_letter_text_round_trip_keeps_counts() -> None:
    payload = _payload()
    text, paths = redact_credential_fields_in_text(json.dumps({"payload": payload}))
    assert paths == ()
    out = json.loads(text)
    for field in _COUNT_FIELDS:
        assert out["payload"][field] == payload[field]


def test_credential_beside_counts_is_listed_as_redacted() -> None:
    payload = {**_payload(), "access_token": _SENTINEL}
    text, paths = redact_credential_fields_in_text(json.dumps({"payload": payload}))
    assert paths == ("payload.access_token",)
    assert _SENTINEL not in text

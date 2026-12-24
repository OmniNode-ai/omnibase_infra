# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Token-count fields are not credentials (OMN-27931, follow-on to OMN-18385 AC3).

RED ON ``origin/dev``. ``is_credential_field_name`` reached the bare fragment
``token`` for ``cumulative_input_tokens``, ``cumulative_output_tokens`` and
``tokens_to_compliance`` because none of them is in
``NON_CREDENTIAL_FIELD_NAMES`` and none ends in a non-credential suffix. Read
live on the dev bus on 2026-12-19, ``onex.dlq.omnimarket.gateway-workflow-terminal-malformed.v1``
held 2759 ``delegation-completed`` and 229 ``delegation-failed`` records whose
``redacted_fields`` named exactly those three paths, so the replay engine
refused every one of them as an incomplete body.

The fixture is the scalar fields of one recorded ``delegation-completed``
payload; the count values are the recorded values. Credentials placed beside
them are sentinels, never real values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omnibase_infra.utils.util_dlq_credential_redaction import (
    DLQ_REDACTION_MARKER,
    is_credential_field_name,
    redact_credential_fields,
    redact_credential_fields_in_text,
)

pytestmark = pytest.mark.unit

_FIXTURE = (
    Path(__file__).parent / "fixtures" / "delegation_completed_payload_recorded.json"
)
_COUNT_FIELDS = (
    "cumulative_input_tokens",
    "cumulative_output_tokens",
    "tokens_to_compliance",
)
_SENTINEL = "sentinel-credential-value-not-real"


def _recorded_body() -> dict[str, object]:
    loaded = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return {"payload": loaded["payload"]}


def test_recorded_delegation_completed_payload_keeps_its_count_fields() -> None:
    body = _recorded_body()
    redacted, paths = redact_credential_fields(body)
    assert paths == ()
    assert redacted == body
    payload = redacted["payload"]
    for field in _COUNT_FIELDS:
        assert isinstance(payload[field], int), field


def test_recorded_body_as_text_is_returned_unchanged() -> None:
    text = json.dumps(_recorded_body())
    redacted, paths = redact_credential_fields_in_text(text)
    assert paths == ()
    assert redacted == text


@pytest.mark.parametrize(
    "name",
    [
        *_COUNT_FIELDS,
        "tokens_in",
        "tokens_out",
        "input_token_budget",
        "input_tokens_measured",
        "cumulativeInputTokens",
        "Tokens-To-Compliance",
    ],
)
def test_count_field_names_are_not_credentials(name: str) -> None:
    assert is_credential_field_name(name) is False


@pytest.mark.parametrize(
    "name",
    [
        "access_token",
        "refresh_token",
        "id_token",
        "session_token",
        "gateway_token",
        "bearer_token",
        "auth_token",
        "api_token",
        "api_key",
        "client_secret",
        "password",
        "authorization",
        "token",
        "secret",
        "cumulative_access_token",
        "tokens_access_token",
        "tokens_to_compliance_token",
    ],
)
def test_real_credential_names_are_still_credentials(name: str) -> None:
    assert is_credential_field_name(name) is True


def test_credentials_beside_the_count_fields_are_still_redacted() -> None:
    body = _recorded_body()
    payload = body["payload"]
    assert isinstance(payload, dict)
    payload["access_token"] = _SENTINEL
    payload["refresh_token"] = _SENTINEL
    payload["api_key"] = _SENTINEL
    payload["client_secret"] = _SENTINEL
    payload["metrics"] = {"cumulative_input_tokens": 1, "id_token": _SENTINEL}

    redacted, paths = redact_credential_fields(body)

    assert _SENTINEL not in json.dumps(redacted)
    assert set(paths) == {
        "payload.access_token",
        "payload.refresh_token",
        "payload.api_key",
        "payload.client_secret",
        "payload.metrics.id_token",
    }
    out_payload = redacted["payload"]
    assert out_payload["access_token"] == DLQ_REDACTION_MARKER
    for field in _COUNT_FIELDS:
        assert out_payload[field] == payload[field]
    assert out_payload["metrics"]["cumulative_input_tokens"] == 1

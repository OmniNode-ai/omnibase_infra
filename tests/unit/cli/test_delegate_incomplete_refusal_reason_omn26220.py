# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A harness refusal in an incomplete receipt stays readable (OMN-26220).

``sanitize_error_string`` withholds a whole message when it holds a word such as
``token`` or ``credential``, so every harness refusal reached the receipt as
``[REDACTED - potentially sensitive data]``. The receipt keeps the refusal's reason
and takes the secret out, as ``_redact_refusal_text`` does for the CLI's own refusals.
"""

from __future__ import annotations

from omnibase_infra.models.delegation.model_delegate_incomplete_terminal import (
    ModelDelegateIncompleteTerminal,
)

_REFUSAL = (
    "harness backend refused: not_house_tenant; the harness holds no credential "
    "for this tenant and the token budget was not consulted"
)


def _classify(error: str, reason: str) -> ModelDelegateIncompleteTerminal:
    return ModelDelegateIncompleteTerminal.from_envelope(
        {"result": {"workflow_result": "failed", "error": error}}, reason=reason
    )


def test_a_refusal_that_merely_names_a_credential_keeps_its_reason() -> None:
    terminal = _classify(_REFUSAL, _REFUSAL)
    assert terminal.failure_reason == _REFUSAL
    assert terminal.known["runtime_error"] == _REFUSAL
    assert terminal.known["resolution_error"] == _REFUSAL


def test_a_secret_in_the_refusal_is_removed_and_the_reason_kept() -> None:
    secret = "sk-ant-api03-abcdefghijklmnop"
    text = f"harness refused: not_logged_in; api_key={secret} was rejected"
    terminal = _classify(text, text)
    for shown in (
        terminal.failure_reason,
        str(terminal.known["runtime_error"]),
        str(terminal.known["resolution_error"]),
    ):
        assert secret not in shown
        assert "REDACTED" in shown
        assert "not_logged_in" in shown

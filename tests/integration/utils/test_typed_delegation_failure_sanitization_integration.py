# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Integration coverage for typed delegation failures through the sanitizer (OMN-27892).

Runs the two recorded delegate-skill terminal messages through the package's public
``omnibase_infra.utils`` surface, the path an error payload takes before it reaches a
caller, and asserts the typed code and the key slot names survive while a value does not.
"""

from __future__ import annotations

from omnibase_infra.utils import sanitize_error_string

_REDACTED = "[REDACTED - potentially sensitive data]"
_ABSENT = (
    "credential_absent: the secret store holds no value for "
    "slot 1 llm.anthropic.review_api_key, slot 2 llm.anthropic.api_key_5; "
    "register a value for each name in the store, then run again"
)
_EXHAUSTED = (
    "credentials_exhausted: every credential of anthropic was refused or absent "
    "(slot 1 refused, slot 2 absent); add credit or a key, then run again"
)


def test_typed_delegation_failure_terminal_messages_reach_the_caller() -> None:
    assert sanitize_error_string(_ABSENT) == _ABSENT
    assert sanitize_error_string(_EXHAUSTED) == _EXHAUSTED


def test_typed_delegation_failure_with_value_stays_redacted() -> None:
    assert sanitize_error_string(f"{_ABSENT} password=hunter2") == _REDACTED
    assert sanitize_error_string("the credential was rejected") == _REDACTED

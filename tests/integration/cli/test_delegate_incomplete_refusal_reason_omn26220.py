# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""An incomplete delegate receipt keeps a harness refusal's reason (OMN-26220).

Drives the envelope the delegate CLI reads back from the runtime through
``ModelDelegateIncompleteTerminal.from_envelope`` and checks the typed terminal
the receipt is written from, with no stand-in for the redaction.
"""

from __future__ import annotations

import pytest

from omnibase_infra.models.delegation.model_delegate_incomplete_terminal import (
    ModelDelegateIncompleteTerminal,
)

pytestmark = pytest.mark.integration

_SECRET = "sk-ant-api03-abcdefghijklmnop"


def test_receipt_terminal_keeps_reason_and_removes_secret() -> None:
    text = f"harness refused: not_logged_in; api_key={_SECRET} was rejected"
    terminal = ModelDelegateIncompleteTerminal.from_envelope(
        {"result": {"workflow_result": "failed", "error": text}}, reason=text
    )
    for shown in (
        terminal.failure_reason,
        str(terminal.known["runtime_error"]),
        str(terminal.known["resolution_error"]),
    ):
        assert _SECRET not in shown
        assert "not_logged_in" in shown

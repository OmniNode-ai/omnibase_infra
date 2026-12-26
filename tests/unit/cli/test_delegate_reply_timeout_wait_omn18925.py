# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A wait that ends with no terminal says how long it was (OMN-18925 AC15)."""

from __future__ import annotations

import pytest

from omnibase_infra.cli.delegate_terminal_resolver import reply_timeout_error


@pytest.mark.unit
def test_reply_timeout_reason_names_the_seconds_waited() -> None:
    envelope: dict[str, object] = {
        "run_id": "run-alpha",
        "duration_ms": 300_000,
        "result": {
            "workflow_result": "timeout",
            "wire_correlation_id": "corr-beta",
        },
    }

    assert " 300 s" in str(reply_timeout_error(envelope))

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The real client contract stamps every published request with its expiry (OMN-27896).

Loads the committed client contract from the repository tree (no stand-ins) and
checks the payload the client would publish for a point kind and a window kind.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from omnibase_infra.handlers.handler_work_ledger_query import (
    load_work_ledger_query_client_config,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("kind", ["holds", "rows"])
def test_the_real_contract_stamps_requested_at_and_the_callers_bound(
    kind: str,
) -> None:
    config = load_work_ledger_query_client_config()
    before = datetime.now(UTC)
    payload = config.payload_for({"kind": kind}, "corr-1", 45.0)
    stamp = datetime.strptime(
        str(payload["requested_at"]), "%Y-%m-%dT%H:%M:%S.%fZ"
    ).replace(tzinfo=UTC)
    assert stamp >= before.replace(microsecond=0)
    assert payload["max_age_seconds"] == 45.0
    assert payload["correlation_id"] == "corr-1"
    assert payload["kind"] == kind


def test_a_callers_own_stamps_are_kept() -> None:
    config = load_work_ledger_query_client_config()
    payload = config.payload_for(
        {"requested_at": "2026-01-01T00:00:00.000000Z", "max_age_seconds": 5},
        "corr-2",
        45.0,
    )
    assert payload["requested_at"] == "2026-01-01T00:00:00.000000Z"
    assert payload["max_age_seconds"] == 5

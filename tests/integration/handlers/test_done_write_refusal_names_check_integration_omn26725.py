# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Integration: the Done refusal names the failing check end to end (OMN-26725).

Drives the real ``DoneWriteReceiptGuard.decide`` path with a receipt shaped as
the omnimarket verifier prints it, and reads the reason the way omnimarket
does, truncated at 300 characters.
"""

from __future__ import annotations

import asyncio

import pytest

from omnibase_infra.handlers.done_write_receipt_guard import DoneWriteReceiptGuard

pytestmark = pytest.mark.integration

REASON_CAP = 300


def test_refusal_reason_names_failing_check_within_cap() -> None:
    verdict: dict[str, object] = {
        "status": "failed",
        "total_checks": 1,
        "verified_count": 0,
        "failed_count": 1,
        "checks": [
            {
                "evidence_id": "dod-integration-key",
                "status": "failed",
                "message": "CONTRACT_MISSING: no merged contract for the ticket",
            }
        ],
    }

    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        return (
            {"result_model": "omnimarket.ModelDodVerifyState", "result": verdict},
            1,
            "",
        )

    decision = asyncio.run(
        DoneWriteReceiptGuard(run_dod_verify=_run).decide(
            ticket_id="OMN-26725", description=""
        )
    )
    assert not decision.allowed
    head = decision.reason[:REASON_CAP]
    assert "dod-integration-key" in head
    assert "CONTRACT_MISSING" in head
    assert "failed_count=1" in head

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A Done refusal names the failing check, within the 300 chars omnimarket keeps (OMN-26725).

Recorded failure: the refusal read ``dod_verify for OMN-26656 is not a PASS:
status='failed', total_checks=1, ... failed_count=1`` and nothing else, so
fourteen changes chased the wrong layer. The cause (a ``CONTRACT_MISSING`` check)
was in the verdict and never reached the reason, which omnimarket truncates at
300 chars.
"""

from __future__ import annotations

import asyncio

import pytest

from omnibase_infra.handlers.done_write_receipt_guard import (
    DoneWriteReceiptGuard,
)

pytestmark = pytest.mark.unit

REASON_CAP = 300
_MESSAGE = (
    "CONTRACT_MISSING: no product repository carries contracts/<ticket>.yaml "
    "in a merged pull request for <ticket>; onex_change_control is not consulted."
)


def _guard(verdict: dict[str, object]) -> DoneWriteReceiptGuard:
    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        receipt: dict[str, object] = {
            "result_model": "omnimarket.ModelDodVerifyState",
            "result": verdict,
        }
        return receipt, 1, ""

    return DoneWriteReceiptGuard(run_dod_verify=_run)


def _failed(checks: list[dict[str, object]]) -> dict[str, object]:
    return {
        "status": "failed",
        "total_checks": len(checks),
        "verified_count": 0,
        "failed_count": len(checks),
        "checks": checks,
    }


def test_refusal_leads_with_the_failing_check_inside_the_cap() -> None:
    verdict = _failed(
        [
            {"evidence_id": "dod-own-key", "status": "failed", "message": _MESSAGE},
        ]
    )
    decision = asyncio.run(
        _guard(verdict).decide(ticket_id="OMN-26656", description="")
    )
    assert not decision.allowed
    head = decision.reason[:REASON_CAP]
    assert "CONTRACT_MISSING" in head
    assert "dod-own-key" in head
    assert "total_checks=1" in head
    assert "failed_count=1" in head


def test_first_failed_or_skipped_check_is_named_not_a_verified_one() -> None:
    verdict = _failed(
        [
            {"evidence_id": "dod-ok", "status": "verified", "message": "fine"},
            {"evidence_id": "dod-skip", "status": "skipped", "message": "SKIPPED_X"},
            {"evidence_id": "dod-bad", "status": "failed", "message": "BAD_Y"},
        ]
    )
    decision = asyncio.run(_guard(verdict).decide(ticket_id="OMN-1", description=""))
    head = decision.reason[:REASON_CAP]
    assert "dod-skip" in head
    assert "dod-ok" not in head


def test_long_message_is_cut_so_counts_still_fit() -> None:
    verdict = _failed(
        [{"evidence_id": "dod-long", "status": "failed", "message": "X" * 2000}]
    )
    decision = asyncio.run(_guard(verdict).decide(ticket_id="OMN-1", description=""))
    assert len(decision.reason) <= REASON_CAP
    assert "failed_count=1" in decision.reason


def test_no_failing_check_record_keeps_the_counts_reason() -> None:
    decision = asyncio.run(
        _guard(_failed([])).decide(ticket_id="OMN-1", description="")
    )
    assert "is not a PASS" in decision.reason

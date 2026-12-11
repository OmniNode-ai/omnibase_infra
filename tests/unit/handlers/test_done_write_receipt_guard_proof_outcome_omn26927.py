# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The Done write follows the proof outcome under the declared budget (OMN-26927).

AC2: a ticket whose proof passed is allowed, and the guard hands the verifier the
declared budget (not the retired 300 s). AC3: a ticket with a failed proof item
is still refused, and a verifier that reached no output (a timeout) is refused
too, never allowed.
"""

from __future__ import annotations

import asyncio

import pytest

from omnibase_infra.handlers.done_write_receipt_guard import (
    DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS,
    DoneWriteReceiptGuard,
)
from omnibase_infra.models.operational_timeouts import TIMEOUTS

pytestmark = pytest.mark.unit

_TICKET = "OMN-26656"
_DESCRIPTION = "## Acceptance criteria\n\n- [ ] AC1: the thing holds\n"


def _verdict(failed: int) -> dict[str, object]:
    verified = 30
    checks: list[dict[str, str]] = [
        {
            "evidence_id": f"dod-{i}",
            "status": "verified",
            "proof_class": "behavior",
            "binds_ac": ["AC1"],
            "message": "",
        }
        for i in range(verified)
    ]
    if failed:
        checks.append({"evidence_id": "dod-bad", "status": "failed", "message": "no"})
    return {
        "status": "failed" if failed else "verified",
        "total_checks": verified + failed,
        "verified_count": verified,
        "failed_count": failed,
        "skipped_count": 0,
        "non_probative_count": 0,
        "checks": checks,
    }


def _guard(
    result: dict[str, object] | None, seen: list[float], error: str = ""
) -> DoneWriteReceiptGuard:
    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        seen.append(timeout)
        if result is None:
            return None, -1, error
        return (
            {"result_model": "omnimarket.ModelDodVerifyState", "result": result},
            0 if not result["failed_count"] else 1,
            "",
        )

    return DoneWriteReceiptGuard(run_dod_verify=_run, cwd="", state_dir="")


def test_proven_ticket_is_allowed_under_the_declared_budget() -> None:
    seen: list[float] = []
    decision = asyncio.run(
        _guard(_verdict(0), seen).decide(ticket_id=_TICKET, description=_DESCRIPTION)
    )
    assert decision.allowed, decision.reason
    assert seen == [TIMEOUTS.done_write_verify_seconds]
    assert seen[0] == DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS
    assert seen[0] > 300.0


def test_failed_proof_item_is_refused() -> None:
    decision = asyncio.run(
        _guard(_verdict(1), []).decide(ticket_id=_TICKET, description="")
    )
    assert not decision.allowed
    assert "dod-bad" in decision.reason


def test_verifier_timeout_is_refused_not_allowed() -> None:
    decision = asyncio.run(
        _guard(None, [], "timed out").decide(ticket_id=_TICKET, description="")
    )
    assert not decision.allowed
    assert "timed out" in decision.reason

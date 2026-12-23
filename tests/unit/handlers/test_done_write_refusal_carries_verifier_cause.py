# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A Done write whose verifier reached no check says why (OMN-26927).

Recorded failure: the runtime verifier returned ``status=unresolved`` with
``total_checks=0`` and the refusal reason carried the counts only, so the cause
in the verdict's ``unresolved_cause`` and ``error_message`` never reached the
write's own terminal.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers.done_write_receipt_guard import DoneWriteReceiptGuard

pytestmark = pytest.mark.unit

#: The write's terminal keeps this many characters of the reason (OMN-25667).
_TERMINAL_LIMIT = 4500
#: A shorter consumer keeps this many (OMN-26725).
_SHORT_LIMIT = 300

_CAUSE = "dispatch_budget_not_declared"
_MESSAGE = (
    "DISPATCH_BUDGET_NOT_DECLARED: OMN-21150 was refused before any check ran: "
    "DOD_VERIFY_START_BUDGET_S is absent, malformed or not below the dispatch "
    "deadline. The overlay must declare the start-command budget (540 s); no "
    "default is assumed."
)

_STATE_ARM = "omnimarket.ModelDodVerifyState"
_SUMMARY_ARM = "omnibase_core.ModelReceiptRuntimeSummary"


def _verdict(**fields: object) -> dict[str, object]:
    return {
        "status": "unresolved",
        "total_checks": 0,
        "verified_count": 0,
        "failed_count": 0,
        "checks": [],
        **fields,
    }


def _decide(verdict: dict[str, object], state_dir: str, arm: str = _STATE_ARM) -> str:
    receipt: dict[str, object] = {
        "result_model": arm,
        "result": verdict if arm == _STATE_ARM else {"terminal_payload": verdict},
    }

    async def _run(
        ticket_id: str, cwd: str, timeout: float
    ) -> tuple[dict[str, object] | None, int, str]:
        return receipt, 1, ""

    decision = asyncio.run(
        DoneWriteReceiptGuard(run_dod_verify=_run, state_dir=state_dir).decide(
            ticket_id="OMN-21150", description=""
        )
    )
    assert not decision.allowed
    assert len(decision.reason) <= _TERMINAL_LIMIT
    return decision.reason


@pytest.mark.parametrize("arm", [_STATE_ARM, _SUMMARY_ARM])
def test_refusal_carries_cause_and_error_message(tmp_path: Path, arm: str) -> None:
    reason = _decide(
        _verdict(unresolved_cause=_CAUSE, error_message=_MESSAGE), str(tmp_path), arm
    )
    assert _CAUSE in reason
    assert _MESSAGE in reason
    assert "total_checks=0" in reason


def test_cause_and_missing_setting_survive_a_short_truncation(tmp_path: Path) -> None:
    reason = _decide(
        _verdict(unresolved_cause=_CAUSE, error_message=_MESSAGE), str(tmp_path)
    )
    (path,) = tmp_path.rglob("OMN-21150-*.json")
    head = reason[:_SHORT_LIMIT]
    assert _CAUSE in head
    assert path.name in head
    assert "DOD_VERIFY_START_BUDGET_S" in head


def test_error_message_without_an_unresolved_cause_is_carried(tmp_path: Path) -> None:
    reason = _decide(
        _verdict(status="failed", error_message="no contract found for OMN-21150"),
        str(tmp_path),
    )
    assert "no contract found for OMN-21150" in reason


def test_unresolved_cause_without_a_message_is_carried(tmp_path: Path) -> None:
    reason = _decide(_verdict(unresolved_cause="ticket_unavailable"), str(tmp_path))
    assert "ticket_unavailable" in reason


def test_over_long_message_keeps_its_head_and_the_counts(tmp_path: Path) -> None:
    reason = _decide(
        _verdict(unresolved_cause=_CAUSE, error_message="head-marker " + "x" * 9000),
        str(tmp_path),
    )
    assert "head-marker" in reason
    assert "total_checks=0" in reason


def test_credential_value_in_the_message_is_not_carried(tmp_path: Path) -> None:
    secret = "postgresql://svc:" + "hunter2hunter2" + "@db.invalid:5432/onex"
    reason = _decide(
        _verdict(unresolved_cause=_CAUSE, error_message=f"connect failed: {secret}"),
        str(tmp_path),
    )
    assert "hunter2hunter2" not in reason
    assert _CAUSE in reason


def test_no_cause_and_no_message_keeps_the_counts_reason(tmp_path: Path) -> None:
    reason = _decide(_verdict(), str(tmp_path))
    assert reason.startswith("dod_verify for OMN-21150 is not a PASS")

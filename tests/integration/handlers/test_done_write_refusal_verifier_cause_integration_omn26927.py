# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""A real verifier subprocess that reached no check names its cause (OMN-26927).

The guard's own runner launches the process and parses its stdout; only the
program it launches is a stand-in that prints the recorded receipt and exits 1.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from omnibase_infra.handlers import done_write_receipt_guard as guard_module

pytestmark = pytest.mark.integration


def test_subprocess_verdict_cause_reaches_the_refusal_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = {
        "result_model": "omnimarket.ModelDodVerifyState",
        "result": {
            "status": "unresolved",
            "total_checks": 0,
            "verified_count": 0,
            "failed_count": 0,
            "checks": [],
            "unresolved_cause": "dispatch_budget_not_declared",
            "error_message": "DOD_VERIFY_START_BUDGET_S is absent",
        },
    }
    program = f"import sys; print({json.dumps(receipt)!r}); sys.exit(1)"
    monkeypatch.setattr(
        guard_module,
        "dod_verify_argv",
        lambda ticket_id, **_: [sys.executable, "-c", program],
    )

    decision = asyncio.run(
        guard_module.DoneWriteReceiptGuard(state_dir=str(tmp_path)).decide(
            ticket_id="OMN-21150", description=""
        )
    )

    assert not decision.allowed
    assert "dispatch_budget_not_declared" in decision.reason
    assert "DOD_VERIFY_START_BUDGET_S is absent" in decision.reason
    (verdict_file,) = tmp_path.rglob("OMN-21150-*.json")
    assert verdict_file.name in decision.reason

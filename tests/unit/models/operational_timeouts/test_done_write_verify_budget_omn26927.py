# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The done-write verifier budget fits a real proven ticket's verifier run (OMN-26927).

Lab reading, 2026-12-06 on h051: ``node_dod_verify --ticket-id OMN-26656
--execution-audience hosted`` took 383 s in the verifier (392 s wall) after the
shared-command memoisation of omnimarket#7369, against a 300 s budget, which is
how the closer's Done write for a proven ticket was refused with a verifier
timeout. The budget must exceed that reading and stay under the runtime's 600 s
dispatch deadline.
"""

from __future__ import annotations

import pytest

from omnibase_infra.handlers import done_write_receipt_guard
from omnibase_infra.models.operational_timeouts import TIMEOUTS

pytestmark = pytest.mark.unit

_MEASURED_VERIFIER_WALL_S = 392.7
_DISPATCH_DEADLINE_S = 600.0


def test_budget_exceeds_the_measured_verifier_run() -> None:
    assert TIMEOUTS.done_write_verify_seconds > _MEASURED_VERIFIER_WALL_S


def test_budget_stays_under_the_dispatch_deadline() -> None:
    assert TIMEOUTS.done_write_verify_seconds < _DISPATCH_DEADLINE_S


def test_guard_default_is_the_declared_budget() -> None:
    assert (
        TIMEOUTS.done_write_verify_seconds
        == done_write_receipt_guard.DEFAULT_DOD_VERIFY_TIMEOUT_SECONDS
    )

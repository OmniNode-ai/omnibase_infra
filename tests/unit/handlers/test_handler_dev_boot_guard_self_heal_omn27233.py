# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Self-healing is configured, not reflexive: readiness is not liveness (OMN-27233).

Recorded incident, 2026-12-12: the dev deploy boot guard counted a slow cold start as
failure (the ledger proof asks 3 x 30 s right after compose, before the ledger reader
group joined) and its rollback recreated the runtime, which dropped the reader a second
time. A dependency that is not ready yet is not a reason to recreate a runtime that is
alive; a runtime that is not alive still is. Every heal action leaves one receipt.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path
from typing import Any

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard_mod
from tests.unit.handlers.test_handler_dev_boot_guard_companion_lane import (
    NEW_REVISION,
    OLD_REVISION,
    _deploy_new_runtime_then,
    _family,
    _guard,
    _Host,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
NOT_READY = "work ledger: no answer within 30s on each of 3 attempts"


def _receipt(host: _Host) -> dict[str, Any]:
    receipts = [
        v for k, v in host.written.items() if k.name.startswith("heal-receipt-")
    ]
    assert len(receipts) == 1, "every heal action writes exactly one receipt"
    receipt: dict[str, Any] = receipts[0]
    return receipt


def test_dependency_not_ready_keeps_the_living_runtime(tmp_path: Path) -> None:
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError, match="no answer within 30s"):
        with guard.protect("job-1", "c" * 40, lambda error: None):
            _deploy_new_runtime_then(
                host, guard_mod.DevDependencyNotReadyError(NOT_READY)
            )

    assert not host.restored, (
        "a runtime that is alive is never recreated for a slow dependency"
    )
    receipt = _receipt(host)
    assert receipt["action"] == "kept_running"
    assert NOT_READY in receipt["failed"]
    assert receipt["reading_after"]["runtime_healthy"] is True
    assert receipt["reading_after"]["revision"] == NEW_REVISION


def test_kept_runtime_error_names_the_applied_revision_and_unproven_ledger(
    tmp_path: Path,
) -> None:
    """OMN-27397: one bit was carrying two facts; the error now names both."""
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError) as raised:
        with guard.protect("job-4", "c" * 40, lambda error: None):
            _deploy_new_runtime_then(
                host, guard_mod.DevDependencyNotReadyError(NOT_READY)
            )

    assert raised.value.applied_revision == NEW_REVISION
    assert raised.value.proof == "ledger_unproven"
    incident = next(
        v for k, v in host.written.items() if k.name == "incident-job-4.json"
    )
    assert incident["applied_revision"] == NEW_REVISION
    assert incident["proof"] == "ledger_unproven"


def test_restored_runtime_error_names_no_applied_revision(tmp_path: Path) -> None:
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError) as raised:
        with guard.protect("job-5", "c" * 40, lambda error: None):
            host.containers = _family(NEW_REVISION, health="unhealthy")
            raise guard_mod.DevBootFailedError("compose up failed")

    assert raised.value.applied_revision == ""
    assert raised.value.proof == "failed"


def test_dependency_not_ready_with_dead_runtime_is_still_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proofs: list[object] = []
    monkeypatch.setattr(
        guard_mod,
        "_prove_work_ledger_answers",
        lambda execution: proofs.append(1) or 0.0,
    )
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError):
        with guard.protect("job-2", "c" * 40, lambda error: None):
            host.containers = _family(NEW_REVISION, health="unhealthy")
            raise guard_mod.DevDependencyNotReadyError(NOT_READY)

    assert host.restored, "liveness failed, so the retained family is restored"
    receipt = _receipt(host)
    assert receipt["action"] == "restored"
    assert receipt["reading_after"]["revision"] == OLD_REVISION
    assert proofs, "a restore waits for the ledger before the heal is counted"
    assert receipt["reading_after"]["ledger"] == "ready"


def test_unrelated_failure_restore_writes_one_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard_mod, "_prove_work_ledger_answers", lambda execution: 0.0)
    host = _Host()
    guard = _guard(host, tmp_path)

    with pytest.raises(guard_mod.DevBootRecoveryError):
        with guard.protect("job-3", "c" * 40, lambda error: None):
            host.containers = _family(NEW_REVISION, health="unhealthy")
            raise guard_mod.DevBootFailedError("compose up failed")

    receipt = _receipt(host)
    assert receipt["job"] == "job-3"
    assert receipt["action"] == "restored"
    assert "compose up failed" in receipt["failed"]


def _proof_checkout(tmp_path: Path, contract_extra: str) -> types.SimpleNamespace:
    contract = tmp_path / guard_mod.WORK_LEDGER_CONTRACT
    contract.parent.mkdir(parents=True)
    contract.write_text(
        "post_roll_proof:\n"
        "  argv: [ledger, query]\n"
        "  timeout_s: 30\n"
        "  attempts: 3\n" + contract_extra,
        encoding="utf-8",
    )
    return types.SimpleNamespace(
        REPO_DIR=str(tmp_path), WORKSPACE_ROOT=str(tmp_path), subprocess=subprocess
    )


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _slow_ledger(clock: _Clock, answers_after: float) -> Any:
    def run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if clock.now < answers_after:
            clock.now += timeout
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, '{"rows": []}', "")

    return run


def test_proof_waits_for_the_declared_ready_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(guard_mod, "time", clock)
    # These tests drive the retry window; the readiness gate has its own tests.
    monkeypatch.setattr(guard_mod, "_await_proof_readiness", lambda *_: None)
    execution = _proof_checkout(
        tmp_path, "  ready_wait_s: 300\n  retry_interval_s: 10\n"
    )
    execution._run = _slow_ledger(clock, answers_after=200)

    guard_mod._prove_work_ledger_answers(execution)

    assert clock.now >= 200, (
        "the reader group joined at 200 s and the proof waited for it"
    )


def test_proof_gives_up_as_not_ready_after_the_declared_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _Clock()
    monkeypatch.setattr(guard_mod, "time", clock)
    # These tests drive the retry window; the readiness gate has its own tests.
    monkeypatch.setattr(guard_mod, "_await_proof_readiness", lambda *_: None)
    execution = _proof_checkout(
        tmp_path, "  ready_wait_s: 100\n  retry_interval_s: 10\n"
    )
    execution._run = _slow_ledger(clock, answers_after=10_000)

    with pytest.raises(
        guard_mod.DevDependencyNotReadyError, match="no answer within 30s"
    ):
        guard_mod._prove_work_ledger_answers(execution)
    assert clock.now >= 100


def test_real_contract_declares_the_ready_window() -> None:
    import yaml

    declared = yaml.safe_load(
        (REPO_ROOT / guard_mod.WORK_LEDGER_CONTRACT).read_text(encoding="utf-8")
    )["post_roll_proof"]
    assert declared["ready_wait_s"] > declared["timeout_s"] * declared["attempts"]
    assert declared["retry_interval_s"] > 0

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The ledger proof waits for the reader group, and a failed proof never recreates (OMN-27233).

Dev deploy jobs 9802c2a2 and 1b9ce7cb (2026-12-12) asked the work ledger three times for
30 s right after the compose step, before the new runtime had joined its ledger reader
consumer group; the proof counted that cold start as failed, the failure path recreated
the container, which dropped the reader again, and every push guard refused for minutes.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_dev_boot_guard as guard
from tests.unit.handlers.test_handler_dev_boot_guard_companion_lane import (
    NEW_REVISION,
    _family,
    _guard,
    _Host,
    _incident,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
DECLARED = guard.yaml.safe_load(
    (REPO_ROOT / guard.WORK_LEDGER_CONTRACT).read_text(encoding="utf-8")
)["post_roll_readiness"]
RUNTIME = DECLARED["runtime_argv"]
GROUP = DECLARED["reader_group_argv"]
MATCH = DECLARED["reader_group_match"]
# The group the dev runtime's ledger query answerer holds, read from the dev lane's
# broker on 2026-12-13 (the node version rides in the name; the declaration matches
# the parts that do not change with it).
LIVE_READER_GROUP = (
    "local.omnimarket.work_ledger_query_effect.consume.1.4.0."
    "__i.runtime-main.__t.onex.cmd.omnimarket.work-ledger-query-requested.v1"
)
KERNEL_GROUP = "onex-runtime-main"


def _listing(*groups: str) -> str:
    rows = [f"0       {name}    Stable" for name in groups]
    return "\n".join(["BROKER  GROUP    STATE", *rows]) + "\n"


class _Cold:
    """A runtime that answers /health after ``healthy_after`` polls and joins after ``joined_after``."""

    def __init__(
        self, tmp_path: Path, *, healthy_after: int, joined_after: int
    ) -> None:
        self.healthy_after = healthy_after
        self.joined_after = joined_after
        self.polls = 0
        self.proof_runs = 0
        self.proof_runs_at_first_probe: int | None = None
        contract = tmp_path / guard.WORK_LEDGER_CONTRACT
        contract.parent.mkdir(parents=True)
        contract.write_text(
            (REPO_ROOT / guard.WORK_LEDGER_CONTRACT).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        self.execution = types.SimpleNamespace(
            REPO_DIR=str(tmp_path),
            WORKSPACE_ROOT=str(tmp_path),
            _run=self.run,
            subprocess=subprocess,
        )

    def run(
        self, command: list[str], timeout: int, *, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        if command == RUNTIME:
            self.polls += 1
            code = 0 if self.polls > self.healthy_after else 22
            return subprocess.CompletedProcess(command, code, "", "")
        if command == GROUP:
            groups = (
                (KERNEL_GROUP, LIVE_READER_GROUP)
                if self.polls > self.joined_after
                else (KERNEL_GROUP,)
            )
            return subprocess.CompletedProcess(command, 0, _listing(*groups), "")
        self.proof_runs += 1
        return subprocess.CompletedProcess(command, 0, "{}", "")


def test_declared_wait_names_the_ledger_reader_group_not_the_kernel_group() -> None:
    assert all(part in LIVE_READER_GROUP for part in MATCH)
    assert not all(part in KERNEL_GROUP for part in MATCH)
    assert KERNEL_GROUP not in " ".join(GROUP), "the kernel group never has the reader"
    assert "--states Stable" in GROUP[-1]
    assert "DEV_KAFKA_SASL_USERNAME" in GROUP[-1], "the broker needs SASL"


def test_group_without_a_stable_reader_is_not_ready() -> None:
    assert not guard._group_listing_has_reader(_listing(KERNEL_GROUP), MATCH)
    assert guard._group_listing_has_reader(_listing(LIVE_READER_GROUP), MATCH)


def test_proof_attempts_start_only_after_runtime_ready_and_group_joined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = _Cold(tmp_path, healthy_after=2, joined_after=4)
    slept: list[float] = []
    monkeypatch.setattr(guard, "_sleep", slept.append)

    guard._prove_work_ledger_answers(cold.execution)

    assert cold.polls == 5, "polled until the group had a member"
    assert cold.proof_runs == 1
    assert slept == [DECLARED["interval_s"]] * 4


def test_readiness_wait_is_bounded_by_the_declared_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cold = _Cold(tmp_path, healthy_after=10**9, joined_after=10**9)
    monkeypatch.setattr(guard, "_sleep", lambda seconds: None)

    with pytest.raises(guard.DevLedgerProofFailedError, match="not ready within"):
        guard._prove_work_ledger_answers(cold.execution)

    assert cold.polls == DECLARED["timeout_s"] // DECLARED["interval_s"]
    assert cold.proof_runs == 0, "no attempt is counted before readiness"


def test_failed_proof_reports_without_recreating_the_serving_runtime(
    tmp_path: Path,
) -> None:
    host = _Host()
    guard_under_test = _guard(host, tmp_path)

    with pytest.raises(guard.DevBootRecoveryError, match="work ledger"):
        with guard_under_test.protect("job-ledger", "c" * 40, lambda error: None):
            host.containers = _family(NEW_REVISION)
            raise guard.DevLedgerProofFailedError(
                "work ledger: no answer within 30s on each of 3 attempts"
            )

    assert not host.restored, "a serving runtime must not be recreated or rolled back"
    incident = _incident(host, tmp_path)
    assert incident["status"] == "failed"
    assert incident["runtime_left_running"] is True

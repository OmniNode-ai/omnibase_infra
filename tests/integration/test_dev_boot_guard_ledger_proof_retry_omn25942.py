# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The post-roll ledger proof retries a timeout on the shipped declaration (OMN-25942).

Drives the real ``_prove_work_ledger_answers`` against the real
``work_ledger_query_client.contract.yaml`` of this checkout: a timed-out read is asked
again up to the declared ``attempts`` and a later answer passes; when every attempt
times out the proof fails.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from deploy_agent import executor as executor_mod

pytestmark = pytest.mark.integration

guard_mod = executor_mod.load_dev_boot_guard()
REPO = Path(__file__).resolve().parents[2]
CONTRACT = REPO / "src/omnibase_infra/contracts/work_ledger_query_client.contract.yaml"
_CONTRACT = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
DECLARED = _CONTRACT["post_roll_proof"]
_READINESS = _CONTRACT["post_roll_readiness"]


def _execution(
    tmp_path: Path, outcomes: list[BaseException | None]
) -> tuple[SimpleNamespace, list[list[str]]]:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv in (_READINESS["runtime_argv"], _READINESS["reader_group_argv"]):
            # OMN-27233: the readiness wait is ready; only proof attempts are counted.
            return subprocess.CompletedProcess(
                argv, 0, " ".join(_READINESS["reader_group_match"]), ""
            )
        calls.append(argv)
        outcome = outcomes[len(calls) - 1]
        if outcome is not None:
            raise outcome
        return subprocess.CompletedProcess(argv, 0, json.dumps({"status": "ok"}), "")

    execution = SimpleNamespace(
        REPO_DIR=str(REPO),
        WORKSPACE_ROOT=str(tmp_path),
        _run=run,
        subprocess=subprocess,
    )
    return execution, calls


def _timeout() -> subprocess.TimeoutExpired:
    return subprocess.TimeoutExpired(cmd="onex", timeout=DECLARED["timeout_s"])


def test_timeouts_before_the_last_declared_attempt_still_pass(tmp_path: Path) -> None:
    attempts = DECLARED["attempts"]
    assert attempts > 1
    execution, calls = _execution(tmp_path, [_timeout()] * (attempts - 1) + [None])
    guard_mod._prove_work_ledger_answers(execution)
    assert len(calls) == attempts


class _Clock:
    now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_every_attempt_timing_out_fails_the_proof_after_the_ready_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard_mod, "time", _Clock())
    attempts = DECLARED["attempts"]
    execution, calls = _execution(tmp_path, [_timeout()] * 1000)
    with pytest.raises(guard_mod.DevDependencyNotReadyError):
        guard_mod._prove_work_ledger_answers(execution)
    window = DECLARED["ready_wait_s"] / DECLARED["retry_interval_s"]
    assert attempts <= len(calls) <= window + 1

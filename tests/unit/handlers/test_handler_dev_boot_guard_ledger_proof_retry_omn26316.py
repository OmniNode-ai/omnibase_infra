# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The post-roll ledger proof allows one retry at a doubled bound (OMN-26316).

Dev job 550b9610 (roll of dc96e296) was undone by ``work ledger: no answer within 30s``
although the read answers between 4.9 s and 19.5 s on an idle host and slower under lane
load. A read that overruns the bound once is read again at twice the bound; a read that
never answers, and any non-zero exit, still fails the roll.
"""

from __future__ import annotations

import subprocess
import types
from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers import handler_dev_boot_guard as guard

pytestmark = pytest.mark.unit

BOUND = 10


def _execution(
    tmp_path: Path, behave: dict[int, object]
) -> tuple[types.SimpleNamespace, list[tuple[list[str], int]]]:
    """A checkout whose ledger read acts per timeout bound: ``behave[bound]``.

    A value that is an exception is raised; a CompletedProcess is returned.
    """
    contract = tmp_path / guard.WORK_LEDGER_CONTRACT
    contract.parent.mkdir(parents=True)
    contract.write_text(
        yaml.safe_dump(
            {
                "post_roll_proof": {
                    "argv": ["ledger", "query", "--query", "rows"],
                    "timeout_s": BOUND,
                }
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[list[str], int]] = []

    def run(command: list[str], timeout: int, **_: object) -> object:
        calls.append((command, timeout))
        outcome = behave[timeout]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return (
        types.SimpleNamespace(
            REPO_DIR=str(tmp_path),
            WORKSPACE_ROOT=str(tmp_path),
            _run=run,
            subprocess=subprocess,
        ),
        calls,
    )


def _answer(
    code: int = 0, out: str = '{"rows": []}'
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, "")


def _timeout(bound: int) -> subprocess.TimeoutExpired:
    return subprocess.TimeoutExpired(cmd="onex", timeout=bound)


def test_read_answering_at_one_point_two_times_the_bound_passes_on_one_retry(
    tmp_path: Path,
) -> None:
    execution, calls = _execution(
        tmp_path, {BOUND: _timeout(BOUND), 2 * BOUND: _answer()}
    )
    guard._prove_work_ledger_answers(execution)
    assert [timeout for _, timeout in calls] == [BOUND, 2 * BOUND]
    # The command's own --timeout follows the bound of the attempt.
    assert [command[-1] for command, _ in calls] == [str(BOUND), str(2 * BOUND)]


def test_read_that_never_answers_still_fails_after_the_one_retry(
    tmp_path: Path,
) -> None:
    execution, calls = _execution(
        tmp_path, {BOUND: _timeout(BOUND), 2 * BOUND: _timeout(2 * BOUND)}
    )
    with pytest.raises(
        guard.DevBootFailedError, match=f"no answer within {2 * BOUND}s"
    ):
        guard._prove_work_ledger_answers(execution)
    assert len(calls) == 2, "exactly one retry"


def test_nonzero_exit_fails_at_once_without_a_retry(tmp_path: Path) -> None:
    execution, calls = _execution(tmp_path, {BOUND: _answer(code=3, out="")})
    with pytest.raises(guard.DevBootFailedError, match="exited 3"):
        guard._prove_work_ledger_answers(execution)
    assert len(calls) == 1


def test_answer_time_is_reported_with_the_attempt_that_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    execution, _ = _execution(tmp_path, {BOUND: _timeout(BOUND), 2 * BOUND: _answer()})
    ticks = iter([100.0, 110.0, 122.0])
    monkeypatch.setattr(guard.time, "monotonic", lambda: next(ticks))
    seen: list[tuple[float, int]] = []
    guard._prove_work_ledger_answers(
        execution,
        record_answer=lambda seconds, attempt: seen.append((seconds, attempt)),
    )
    assert seen == [(12.0, 2)]

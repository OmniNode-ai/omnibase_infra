# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A dev roll is good only when the work ledger answers inside its declared bound (OMN-25942).

Failure first: the dev boot guard judged a roll by Docker health and the runtime health
ports, so a dev runtime that answered both and could not answer a ledger read ended
``success`` and kept its image. The command line and the bound are read from the
``post_roll_proof`` declaration of the deploy-source clone, never typed in the guard.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from deploy_agent import executor as executor_mod
from deploy_agent.executor import DeployExecutor

from tests.unit import test_dev_boot_guard_omn21279 as boot_guard_tests

pytestmark = [pytest.mark.unit, pytest.mark.dev_boot_guard]

docker = boot_guard_tests.docker

CONTRACT = (
    Path(__file__).resolve().parents[4]
    / "src/omnibase_infra/contracts/work_ledger_query_client.contract.yaml"
)
DECLARED = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["post_roll_proof"]
JOB = "0f6a2b1c-2fd2-4c52-8a02-25942f2f2f2f"
COMMIT = boot_guard_tests.GOOD_COMMIT


def _roll(
    tmp_path: Path,
) -> tuple[boot_guard_tests.guard_mod.HandlerDevBootGuard, Mock]:
    executor = DeployExecutor()
    executor.verify = Mock(return_value=[])
    guard = executor_mod.DevBootGuard(executor, tmp_path)
    guard.prepare()
    return guard, Mock()


def _ledger_commands(docker: dict) -> list[list[str]]:
    return [argv for argv in docker["commands"] if argv[0].endswith("/scripts/onex")]


def test_declaration_is_the_ticketed_command_and_bound() -> None:
    assert DECLARED == {
        "argv": ["ledger", "query", "--query", "rows", "--limit", "1"],
        "timeout_s": 30,
        "attempts": 3,
        "ready_wait_s": 300,
        "retry_interval_s": 10,
    }


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_a_ledger_not_ready_in_its_window_fails_the_job_and_keeps_the_living_runtime(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Readiness is not liveness (OMN-27233): the runtime is healthy, only the ledger is late."""
    monkeypatch.setattr(boot_guard_tests.guard_mod, "time", _Clock())
    guard, mark_failed = _roll(tmp_path)
    docker["ledger_raises"] = subprocess.TimeoutExpired(
        cmd="onex", timeout=DECLARED["timeout_s"]
    )
    with pytest.raises(boot_guard_tests.guard_mod.DevBootRecoveryError):
        with guard.protect(JOB, boot_guard_tests.BAD_COMMIT, mark_failed):
            # The roll replaced the runtime: healthy, on another image.
            docker["containers"] = [
                {**container, "Image": "sha256:" + "9" * 64}
                for container in docker["containers"]
            ]
    mark_failed.assert_called_once()
    assert f"work ledger: no answer within {DECLARED['timeout_s']}s" in str(
        mark_failed.call_args
    )
    assert not any("up" in argv for argv in docker["commands"]), (
        "a runtime that is alive is not recreated for a late dependency"
    )
    assert len(_ledger_commands(docker)) >= DECLARED["attempts"]


def test_a_timeout_is_retried_and_a_later_answer_keeps_the_roll(
    tmp_path: Path, docker: dict, caplog: pytest.LogCaptureFixture
) -> None:
    guard, mark_failed = _roll(tmp_path)
    timeout = subprocess.TimeoutExpired(cmd="onex", timeout=DECLARED["timeout_s"])
    docker["ledger_raises"] = [timeout, timeout]
    with caplog.at_level("INFO"):
        with guard.protect(JOB, COMMIT, mark_failed):
            pass
    mark_failed.assert_not_called()
    assert len(_ledger_commands(docker)) == 3
    assert "work ledger proof answered in" in caplog.text
    assert "on attempt 3 of 3" in caplog.text


def test_a_non_timeout_failure_is_not_retried(tmp_path: Path, docker: dict) -> None:
    guard, mark_failed = _roll(tmp_path)
    docker["ledger"], docker["ledger_exit"] = "", 1
    with pytest.raises(boot_guard_tests.guard_mod.DevBootRecoveryError):
        with guard.protect(JOB, COMMIT, mark_failed):
            pass
    assert len(_ledger_commands(docker)) == 1


def test_a_ledger_that_answers_keeps_the_roll_and_runs_the_declared_command(
    tmp_path: Path, docker: dict
) -> None:
    guard, mark_failed = _roll(tmp_path)
    commands_before = len(docker["commands"])
    with guard.protect(JOB, COMMIT, mark_failed):
        pass
    mark_failed.assert_not_called()
    assert not any("up" in argv for argv in docker["commands"][commands_before:])
    (command,) = _ledger_commands(docker)
    assert command == [
        f"{executor_mod.REPO_DIR}/scripts/onex",
        *DECLARED["argv"],
        "--timeout",
        str(DECLARED["timeout_s"]),
    ]
    assert guard.point.current is not None and guard.point.current.revision == COMMIT


@pytest.mark.parametrize(
    ("ledger", "ledger_exit", "cause"),
    [
        ("", 1, "exited 1"),
        ("not json", 0, "not one JSON object"),
        ("[]", 0, "not one JSON object"),
    ],
)
def test_a_command_that_is_not_an_answer_fails_the_roll(
    tmp_path: Path, docker: dict, ledger: str, ledger_exit: int, cause: str
) -> None:
    guard, mark_failed = _roll(tmp_path)
    docker["ledger"], docker["ledger_exit"] = ledger, ledger_exit
    with pytest.raises(boot_guard_tests.guard_mod.DevBootRecoveryError):
        with guard.protect(JOB, COMMIT, mark_failed):
            pass
    assert cause in str(mark_failed.call_args)


def test_a_command_that_cannot_start_fails_the_roll(
    tmp_path: Path, docker: dict
) -> None:
    guard, mark_failed = _roll(tmp_path)
    docker["ledger_raises"] = FileNotFoundError("onex")
    with pytest.raises(boot_guard_tests.guard_mod.DevBootRecoveryError):
        with guard.protect(JOB, COMMIT, mark_failed):
            pass
    assert "could not start" in str(mark_failed.call_args)


def test_the_command_and_bound_come_from_the_declaration_not_the_guard(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    clone = tmp_path / "clone"
    declaration = clone / boot_guard_tests.guard_mod.WORK_LEDGER_CONTRACT
    declaration.parent.mkdir(parents=True)
    declaration.write_text(
        yaml.safe_dump(
            {
                "post_roll_proof": {
                    "argv": ["ledger", "query", "--query", "holds"],
                    "timeout_s": 3,
                    "attempts": 1,
                },
                "post_roll_readiness": yaml.safe_load(
                    CONTRACT.read_text(encoding="utf-8")
                )["post_roll_readiness"],
            }
        )
    )
    guard, mark_failed = _roll(tmp_path / "state")
    monkeypatch.setattr(executor_mod, "REPO_DIR", str(clone))
    with guard.protect(JOB, COMMIT, mark_failed):
        pass
    (command,) = _ledger_commands(docker)
    assert command == [
        f"{clone}/scripts/onex",
        "ledger",
        "query",
        "--query",
        "holds",
        "--timeout",
        "3",
    ]


def test_a_failed_roll_is_not_asked_for_a_ledger_proof(
    tmp_path: Path, docker: dict
) -> None:
    guard, mark_failed = _roll(tmp_path)
    with pytest.raises(boot_guard_tests.guard_mod.DevBootRecoveryError):
        with guard.protect(JOB, COMMIT, mark_failed):
            docker["containers"] = boot_guard_tests._containers(healthy=False)
            raise RuntimeError("compose up failed")
    assert len(_ledger_commands(docker)) == 1, (
        "the roll is not gated on the ledger; the restore is read once, for its receipt"
    )


def test_a_ready_runtime_is_asked_for_the_proof_without_waiting(
    tmp_path: Path, docker: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fake dev host that is ready must not send the guard into the readiness wait.

    The wait polls with real sleeps for the declared window (OMN-27233), so a fake that
    does not answer a probe costs about five minutes per roll and cancels the CI job.
    """
    waited = Mock()
    monkeypatch.setattr(boot_guard_tests.guard_mod, "_sleep", waited)
    guard, mark_failed = _roll(tmp_path)
    with guard.protect(JOB, COMMIT, mark_failed):
        pass
    waited.assert_not_called()
    mark_failed.assert_not_called()
    assert len(_ledger_commands(docker)) == 1

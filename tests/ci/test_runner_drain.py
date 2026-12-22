# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28182: a runner is stopped only at a moment when it holds no job.

On 2026-12-22 a runner that read idle was stopped with a 30 second grace, took a job one second later, and the job was
killed with the container. The drain freezes the listener first and then looks again; the log lines below
are the ones the runner of version 2.338.2 wrote that day.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_drain_policy import ModelRunnerDrainPolicy

pytestmark = pytest.mark.ci

_GROUPS: list[int] = []
JOB = "2fc26854-b93a-58b0-9b2c-076fbbc50bbe"
BUSY, NO_LISTENER = 42, 43


def _line(source: str, text: str, age_seconds: int = 0) -> str:
    at = datetime.now(UTC) - timedelta(seconds=age_seconds)
    return f"[{at:%Y-%m-%d %H:%M:%S}Z INFO {source}] {text}\n"


def _taken(age_seconds: int = 0) -> str:
    return _line(
        "BrokerMessageListener", f"Acknowledging runner request '{JOB}'.", age_seconds
    )


def _finished() -> str:
    return _line(
        "JobDispatcher", f"finish job request for job {JOB} with result: Succeeded"
    )


def _script(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    """A runner folder whose listener and worker are sleepers with the real names."""
    home = tmp_path / "actions-runner"
    (home / "bin").mkdir(parents=True)
    (home / "_diag").mkdir()
    _script(home / "bin" / "Runner.Listener", "while :; do sleep 0.1; done")
    _script(home / "bin" / "Runner.Worker", "sleep 300")
    _script(home / "run.sh", f'"{home}/bin/Runner.Listener" &\nwait $!')
    for name in (".runner", ".credentials"):
        (home / name).write_text("{}\n", encoding="utf-8")
    _GROUPS.clear()
    yield home
    for group in _GROUPS:
        # A group whose processes have ended reads as not permitted on macOS.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(group, signal.SIGKILL)


def _open(argv: list[str], **stdin: int) -> subprocess.Popen[bytes]:
    """A process in a group of its own, which the fixture ends."""
    process = subprocess.Popen(argv, start_new_session=True, **stdin)
    _GROUPS.append(process.pid)
    return process


def _log(home: Path, *lines: str) -> None:
    (home / "_diag" / "Runner_20261222-182210-utc.log").write_text(
        "".join(lines), encoding="utf-8"
    )


def _listener(home: Path) -> subprocess.Popen[bytes]:
    return _open([str(home / "bin" / "Runner.Listener")])


def _state(pid: int) -> str:
    return subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()[:1]


def _start(home: Path, *numbers: float) -> subprocess.Popen[bytes]:
    """``numbers``: how long to wait, how long to settle and when to thaw. Sent on stdin to an isolated Python, as the
    roll sends it into the runner's container."""
    wait, *rest = numbers or (0,)
    drain = _open(
        [sys.executable, "-I", "-", str(wait), str(home), *map(str, rest)],
        stdin=subprocess.PIPE,
    )
    assert drain.stdin is not None
    drain.stdin.write(ModelRunnerDrainPolicy.PROGRAM.encode())
    drain.stdin.close()
    return drain


def _drain(home: Path, *numbers: float) -> int:
    return _start(home, *numbers).wait(timeout=60)


def test_an_idle_listener_is_frozen(home: Path) -> None:
    _log(home, _taken(60), _finished())
    listener = _listener(home)
    assert _drain(home) == 0
    assert _state(listener.pid) == "T"


def test_a_job_taken_before_its_worker_exists_is_busy(home: Path) -> None:
    # The second between the acknowledgement and the worker process, in which a look at the processes reads idle.
    _log(home, _taken())
    listener = _listener(home)
    assert _drain(home) == BUSY
    assert _state(listener.pid) != "T"


def test_a_job_taken_while_the_listener_is_being_frozen_lets_it_go_on(
    home: Path,
) -> None:
    _log(home, _finished())
    listener = _listener(home)
    drain = _start(home, 0, 2)
    deadline = time.monotonic() + 10
    while _state(listener.pid) != "T" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert _state(listener.pid) == "T"
    _log(home, _finished(), _taken())
    assert drain.wait(timeout=20) == BUSY
    assert _state(listener.pid) != "T"


def test_a_worker_is_busy_whatever_the_log_says(home: Path) -> None:
    _log(home, _taken(60), _finished())
    listener = _listener(home)
    worker = _open([str(home / "bin" / "Runner.Worker")])
    assert _drain(home) == BUSY
    assert _state(listener.pid) != "T"
    worker.kill()


def test_a_wait_takes_the_gap_after_the_job(home: Path) -> None:
    _log(home, _taken())
    listener = _listener(home)
    drain = _start(home, 30)
    time.sleep(2)
    assert drain.poll() is None
    assert _state(listener.pid) != "T"
    _log(home, _taken(), _finished())
    assert drain.wait(timeout=20) == 0
    assert _state(listener.pid) == "T"


def test_a_job_github_gave_to_another_runner_does_not_hold_the_runner_for_ever(
    home: Path,
) -> None:
    _log(home, _taken(600))
    _listener(home)
    assert _drain(home) == 0


def test_a_frozen_listener_goes_on_when_nobody_stops_it(home: Path) -> None:
    _log(home, _finished())
    listener = _listener(home)
    assert _drain(home, 0, 0.2, 1) == 0
    deadline = time.monotonic() + 10
    while _state(listener.pid) == "T" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _state(listener.pid) != "T"


def test_no_listener_is_its_own_answer(home: Path) -> None:
    assert _drain(home) == NO_LISTENER


@pytest.mark.parametrize(
    ("answer", "stopped"), [(0, True), (NO_LISTENER, True), (BUSY, False), (125, False)]
)
def test_the_host_stops_only_a_runner_that_was_drained(
    tmp_path: Path, answer: int, stopped: bool
) -> None:
    calls = tmp_path / "calls"
    _script(
        tmp_path / "docker",
        f'echo "$*" >> {calls}\n'
        f'if [ "$1" = exec ]; then grep -q SIGSTOP || exit 9; exit {answer}; fi',
    )
    done = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            ModelRunnerDrainPolicy(wait_seconds=7).drain_then_stop("abc123", BUSY),
        ],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=False,
    )
    assert done.returncode == (0 if stopped else BUSY)
    drain = "exec -i abc123 python3 -I - 7"
    assert calls.read_text().splitlines() == (
        [drain, "stop -t 0 abc123"] if stopped else [drain]
    )

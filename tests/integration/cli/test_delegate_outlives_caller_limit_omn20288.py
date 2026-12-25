# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A delegate run finishes although its caller's shell stops the caller (OMN-20288).

Real processes throughout: a caller starts ``onex delegate`` as a program does
(no terminal) and is cut off after five seconds, while the run needs eight. The
command itself is the real one; only the send is replaced, by a wait that leaves
a file when it ends.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from omnibase_infra.handlers import store_delegate_run_control as run_control

pytestmark = pytest.mark.integration

_CUT_OFF_S = 5.0
_RUN_S = 8.0
_READ_WAIT_S = 60
_RUN_ID = re.compile(r"--read-run ([0-9a-f-]{36})")


def _program(finished: Path, *, run_seconds: float, stored: float | None) -> str:
    """The command with its send replaced, which a detached run starts again."""
    return (
        "import os, pathlib, sys, time, types\n"
        "from omnibase_infra.cli import cli_delegate\n"
        "def _send(**_kwargs):\n"
        f"    time.sleep({run_seconds})\n"
        f"    pathlib.Path({str(finished)!r}).write_text('finished')\n"
        "    print('ANSWER')\n"
        "    return 0\n"
        "cli_delegate.run_delegate = _send\n"
        "cli_delegate._DETACHED_COMMAND = "
        "(sys.executable, '-c', os.environ['OMN20288_PROGRAM'])\n"
        "reader = types.ModuleType('omnimarket.handlers.delegation_caller_bound_reader')\n"
        f"reader.read_caller_wait_seconds = lambda: {stored!r}\n"
        "sys.modules[reader.__name__] = reader\n"
        "cli_delegate.delegate_command()\n"
    )


def _start(
    tmp_path: Path,
    *,
    run_seconds: float = _RUN_S,
    stored: float | None = None,
    agent_shell: bool = False,
    before: tuple[str, ...] = (),
) -> subprocess.Popen[str]:
    program = _program(tmp_path / "finished", run_seconds=run_seconds, stored=stored)
    environ = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    environ["OMN20288_PROGRAM"] = program
    if agent_shell:
        # The agent's shell leads the group and starts the command as its child.
        environ["CLAUDECODE"] = "1"
        before = ("bash", "-c", '"$@"; exit $?', "bash", *before)
    return subprocess.Popen(
        [
            *before,
            sys.executable,
            "-c",
            program,
            "say hello",
            "--bus",
            "inmemory",
            "--state-root",
            str(tmp_path / "state"),
            "--json",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environ,
        start_new_session=True,
    )


def _read(tmp_path: Path, run_id: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from omnibase_infra.cli.cli_delegate import delegate_command; "
            "delegate_command()",
            "--read-run",
            run_id,
            "--wait",
            str(_READ_WAIT_S),
            "--state-root",
            str(tmp_path / "state"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=_READ_WAIT_S + 30,
    )


def _assert_finished(tmp_path: Path, run_id: str) -> None:
    answer = _read(tmp_path, run_id)
    assert answer.returncode == 0, answer.stderr
    assert "ANSWER" in answer.stdout
    assert (tmp_path / "finished").read_text(encoding="utf-8") == "finished"


def _descendants(pid: int) -> list[int]:
    listed = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=True
    ).stdout
    pairs = [tuple(map(int, line.split())) for line in listed.splitlines()]
    found, open_pids = [], [pid]
    while open_pids:
        parent = open_pids.pop()
        children = [p for p, pp in pairs if pp == parent]
        found += children
        open_pids += children
    return found


def test_a_caller_stopped_after_5_s_leaves_a_run_that_finishes(tmp_path: Path) -> None:
    caller = _start(tmp_path)
    with pytest.raises(subprocess.TimeoutExpired):
        caller.communicate(timeout=_CUT_OFF_S)
    os.killpg(caller.pid, signal.SIGTERM)
    _, stderr = caller.communicate(timeout=10)

    assert not (tmp_path / "finished").exists()
    assert caller.returncode == run_control.EXIT_STILL_RUNNING
    named = _RUN_ID.search(stderr)
    assert named, stderr
    _assert_finished(tmp_path, named.group(1))


def test_a_caller_whose_whole_process_tree_is_killed_leaves_a_run_that_finishes(
    tmp_path: Path,
) -> None:
    """No signal can be answered, and children are found by their parent's id."""
    caller = _start(tmp_path, agent_shell=True)
    with pytest.raises(subprocess.TimeoutExpired):
        caller.communicate(timeout=_CUT_OFF_S)
    for pid in [*_descendants(caller.pid), caller.pid]:
        os.kill(pid, signal.SIGKILL)
    _, stderr = caller.communicate(timeout=10)

    # The id was said at once, so a kill that allows no last word loses nothing.
    named = _RUN_ID.search(stderr)
    assert named, stderr
    _assert_finished(tmp_path, named.group(1))


@pytest.mark.skipif(shutil.which("timeout") is None, reason="no timeout command here")
def test_an_enclosing_timeout_command_is_read_and_the_run_handed_over_before_it(
    tmp_path: Path,
) -> None:
    caller = _start(tmp_path, before=("timeout", "-s", "KILL", str(int(_CUT_OFF_S))))
    _, stderr = caller.communicate(timeout=30)

    assert caller.returncode == run_control.EXIT_STILL_RUNNING, stderr
    named = _RUN_ID.search(stderr)
    assert named, stderr
    _assert_finished(tmp_path, named.group(1))


def test_in_an_agent_shell_the_stored_time_hands_the_run_over(tmp_path: Path) -> None:
    caller = _start(tmp_path, stored=_CUT_OFF_S, agent_shell=True)
    stdout, stderr = caller.communicate(timeout=30)

    assert caller.returncode == run_control.EXIT_STILL_RUNNING, stderr
    named = _RUN_ID.search(stderr)
    assert named, stderr
    assert named.group(1) in stdout
    assert '"status": "pending"' in stdout
    _assert_finished(tmp_path, named.group(1))


def test_a_caller_with_no_limit_waits_past_the_stored_time_for_its_answer(
    tmp_path: Path,
) -> None:
    caller = _start(tmp_path, stored=2.0)
    stdout, stderr = caller.communicate(timeout=60)

    assert caller.returncode == 0, stderr
    assert "ANSWER" in stdout
    assert "--read-run" not in stderr


def test_a_run_that_ends_in_time_answers_as_before(tmp_path: Path) -> None:
    began = time.monotonic()
    caller = _start(tmp_path, run_seconds=0.1)
    stdout, stderr = caller.communicate(timeout=60)

    assert time.monotonic() - began < 30
    assert caller.returncode == 0, stderr
    assert "ANSWER" in stdout
    assert "--read-run" not in stderr
    assert (tmp_path / "finished").is_file()

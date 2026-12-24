# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The host store reader hands its process over to the command it starts (OMN-28299).

A unit that keeps its containers across a restart signals its main process alone. That
process has to be the command itself: a reader that waits for a child takes the signal,
and the child lives on holding its ports.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from omnibase_infra.nodes.node_setup_local_provision_effect import (
    runtime_host_store_env as host_store,
)

pytestmark = pytest.mark.unit


def _reader_argv(tmp_path: Path, *command: str) -> list[str]:
    """The reader run by path, as a unit runs it, with a name the environment already holds."""
    return [
        sys.executable,
        "-I",
        str(Path(host_store.__file__)),
        str(tmp_path / "identity-not-read"),
        "--folder",
        "/shared/env",
        "--timeout-seconds",
        "5",
        "--only-unset",
        "PRESET",
        "--",
        *command,
    ]


def _start(tmp_path: Path, *command: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        _reader_argv(tmp_path, *command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={"PRESET": "kept-from-the-environment", "PATH": os.defpath},
        start_new_session=True,
    )


def test_host_store_env_execs_command(
    tmp_path: Path,
) -> None:
    script = "import os; print(os.getpid(), os.environ['PRESET'])"
    started = _start(tmp_path, sys.executable, "-c", script)
    out, err = started.communicate(timeout=60)
    assert started.returncode == 0, err
    assert out == f"{started.pid} kept-from-the-environment\n"


def test_a_stop_signal_to_the_started_process_ends_the_command(tmp_path: Path) -> None:
    """The command is signalled by the id the unit holds, and nothing is left behind it."""
    script = "import os, time; print(os.getpid(), flush=True); time.sleep(120)"
    started = _start(tmp_path, sys.executable, "-c", script)
    assert started.stdout is not None
    command_pid = int(started.stdout.readline())
    try:
        started.send_signal(signal.SIGTERM)
        started.wait(timeout=30)
        assert command_pid == started.pid
        assert started.returncode == -signal.SIGTERM
    finally:
        if command_pid != started.pid:
            _end(command_pid)
        started.kill()
        started.communicate(timeout=30)


def _end(pid: int) -> None:
    """End a command this test started that outlived the reader."""
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    time.sleep(0.1)


def test_the_command_does_not_inherit_the_interpreters_ignored_signals(
    tmp_path: Path,
) -> None:
    """Python ignores SIGPIPE; a command the reader replaces itself with must not."""
    started = _start(tmp_path, "/bin/sh", "-c", "kill -PIPE $$; echo survived")
    out, _err = started.communicate(timeout=60)
    assert (started.returncode, out) == (-signal.SIGPIPE, "")


def test_a_command_that_cannot_start_fails_with_the_typed_line(tmp_path: Path) -> None:
    started = _start(tmp_path, str(tmp_path / "no-such-command"))
    _out, err = started.communicate(timeout=60)
    assert started.returncode == 1
    assert "HOST_STORE_ENV_FAILED" in err
    assert "did not start: FileNotFoundError" in err

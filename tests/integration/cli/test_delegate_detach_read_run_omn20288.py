# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""``onex delegate --detach`` and ``--read-run`` across real processes (OMN-20288).

The caller is a process of its own that is ended with its whole process group
as soon as ``--detach`` has printed the run id. A second, unrelated process
reads the run back.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from omnibase_infra.handlers import store_delegate_run_control as run_control

pytestmark = pytest.mark.integration

_CLI = (
    "from omnibase_infra.cli.cli_delegate import delegate_command; delegate_command()"
)


def test_a_detached_run_is_read_back_after_its_caller_is_killed(
    tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    caller = (
        "import subprocess, sys, time\n"
        "subprocess.run([sys.executable, '-c', "
        f"{_CLI!r}, 'say hello', '--detach', '--bus', 'inmemory', "
        f"'--state-root', {str(state_root)!r}], check=True)\n"
        "time.sleep(60)\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", caller],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        run_id = process.stdout.readline().strip()
        os.killpg(process.pid, signal.SIGKILL)
    assert str(uuid.UUID(run_id)) == run_id

    read = subprocess.run(
        [
            sys.executable,
            "-c",
            _CLI,
            "--read-run",
            run_id,
            "--wait",
            "60",
            "--state-root",
            str(state_root),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )

    run_dir = state_root / "runs" / run_id
    assert (run_dir / "receipt.json").is_file()
    recorded = (run_dir / run_control.EXIT_FILE).read_text(encoding="utf-8")
    assert read.returncode == int(recorded)
    assert read.stdout == (run_dir / run_control.STDOUT_FILE).read_text(
        encoding="utf-8"
    )

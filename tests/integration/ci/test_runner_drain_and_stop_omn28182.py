# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28182: the lines the roll runs on a host, the drain in them and a listener process, together.

``docker exec`` runs the drain here on a folder with the runner's own process names and log lines, and ``docker stop`` kills
its processes, as the end of a container does. The job that was lost on 2026-12-22 was taken between the check and the stop.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from omnibase_infra.models.model_runner_drain_policy import ModelRunnerDrainPolicy

pytestmark = pytest.mark.integration
JOB = "2fc26854-b93a-58b0-9b2c-076fbbc50bbe"


def _executable(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize("wait", [0, 20])
def test_a_job_taken_just_before_the_roll_is_not_killed(
    tmp_path: Path, wait: int
) -> None:
    home = tmp_path / "actions-runner"
    (home / "bin").mkdir(parents=True)
    (home / "_diag").mkdir()
    _executable(home / "bin/Runner.Listener", "while :; do sleep 0.1; done")
    _executable(
        tmp_path / "docker",
        f'if [ "$1" = exec ]; then exec {sys.executable} -I - "${{@: -1}}" {home}; fi\n'
        f"echo stopped >> {tmp_path}/stops; pkill -KILL -f {home}/bin/",
    )
    log = home / "_diag/Runner_20261222-182210-utc.log"
    now = f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S}"
    taken = (
        f"[{now}Z INFO BrokerMessageListener] Acknowledging runner request '{JOB}'.\n"
    )
    log.write_text(taken)
    listener = subprocess.Popen(
        [str(home / "bin/Runner.Listener")], start_new_session=True
    )
    groups = [listener.pid]
    try:
        roll = subprocess.Popen(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                ModelRunnerDrainPolicy(wait_seconds=wait).drain_then_stop("abc", 42),
            ],
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
            start_new_session=True,
        )
        groups.append(roll.pid)
        if wait == 0:
            assert roll.wait(timeout=30) == 42
            assert listener.poll() is None
            assert not (tmp_path / "stops").exists()
            return
        time.sleep(2)
        assert roll.poll() is None
        assert listener.poll() is None
        log.write_text(
            f"{taken}[{now}Z INFO JobDispatcher] finish job request for job {JOB} with result: Succeeded\n"
        )
        assert roll.wait(timeout=30) == 0
        assert listener.wait(timeout=10) != 0
        assert (tmp_path / "stops").read_text() == "stopped\n"
    finally:
        for group in groups:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)

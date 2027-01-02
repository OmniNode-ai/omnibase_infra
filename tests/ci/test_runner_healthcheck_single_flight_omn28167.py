# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The declared runner health check is time limited and never runs twice at once (OMN-28167).

Every runner compose file is read, and the command it declares is run here with
the script path pointed at the checkout and the lock pointed at a temp folder. A
hung step is a ``pgrep`` stand-in that sleeps, first on PATH. The command is
started several times over, as a scheduler that gave up on a run does, and the
test counts how many runs reached the hung step.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from tests.ci._runner_compose_text import read_runner_compose

pytestmark = pytest.mark.ci

REPO_ROOT = Path(__file__).resolve().parents[2]
HEALTHCHECK = REPO_ROOT / "docker" / "runners" / "healthcheck.sh"
DECLARED_SCRIPT = "/opt/onex-runner-hooks/healthcheck.sh"
GUARD = re.compile(
    r"^flock -n (?P<lock>\S+) timeout --kill-after=2 (?P<limit>\d+) "
    rf"{re.escape(DECLARED_SCRIPT)}$"
)
STARTS = 6


def _declared() -> list[tuple[str, str, int | None]]:
    """(where, command, docker timeout seconds) of every runner health check."""
    found = []
    for path in sorted((REPO_ROOT / "docker").glob("docker-compose*runner*.yml")):
        document = yaml.safe_load(read_runner_compose(path))
        blocks = dict(document.get("services") or {})
        blocks.update({k: v for k, v in document.items() if k.startswith("x-")})
        for name, block in blocks.items():
            if not isinstance(block, dict):
                continue
            health = block.get("healthcheck") or {}
            test = health.get("test")
            if test and DECLARED_SCRIPT in " ".join(test):
                seconds = str(health.get("timeout", "")).removesuffix("s")
                found.append(
                    (
                        f"{path.name}:{name}",
                        test[1],
                        int(seconds) if seconds.isdigit() else None,
                    )
                )
    return found


def test_every_runner_declares_the_guarded_command() -> None:
    declared = _declared()
    assert declared, "no runner health check found"
    bad = []
    for where, command, docker_timeout in declared:
        match = GUARD.match(command)
        if not match:
            bad.append(f"{where}: {command}")
        elif docker_timeout is not None and int(match["limit"]) >= docker_timeout:
            bad.append(f"{where}: limit is not under the {docker_timeout}s timeout")
    assert not bad, "\n".join(bad)


def _command(tmp_path: Path, limit: int) -> tuple[str, dict[str, str]]:
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    pgrep = stubs / "pgrep"
    pgrep.write_text(
        f'#!/bin/sh\necho run >> "{tmp_path}/reached"\nexec sleep 60\n',
        encoding="utf-8",
    )
    pgrep.chmod(0o755)
    env = dict(os.environ)
    env.pop("ACTIONS_RUNNER_HOOK_JOB_STARTED", None)
    env["PATH"] = f"{stubs}{os.pathsep}{env['PATH']}"
    env["RUNNER_HOME"] = str(tmp_path / "actions-runner")
    command = _declared()[0][1]
    match = GUARD.match(command)
    assert match, command
    command = command.replace(match["lock"], str(tmp_path / "lock"))
    command = re.sub(r"--kill-after=2 \d+", f"--kill-after=2 {limit}", command)
    return command.replace(DECLARED_SCRIPT, f"bash {HEALTHCHECK}"), env


def _start(command: str, env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        ["sh", "-c", command],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _stop(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, 9)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def _reached(tmp_path: Path) -> int:
    marker = tmp_path / "reached"
    return len(marker.read_text().splitlines()) if marker.exists() else 0


def _wait_for(tmp_path: Path, count: int) -> None:
    deadline = time.monotonic() + 10
    while _reached(tmp_path) < count and time.monotonic() < deadline:
        time.sleep(0.05)


def test_no_second_check_starts_while_one_still_runs(tmp_path: Path) -> None:
    command, env = _command(tmp_path, limit=30)
    running = [_start(command, env)]
    try:
        _wait_for(tmp_path, 1)
        running += [_start(command, env) for _ in range(STARTS - 1)]
        for later in running[1:]:
            assert later.wait(timeout=5) == 1
        assert _reached(tmp_path) == 1
    finally:
        for process in running:
            _stop(process)


def test_a_hung_check_is_ended_at_the_time_limit(tmp_path: Path) -> None:
    command, env = _command(tmp_path, limit=2)
    first = _start(command, env)
    try:
        assert first.wait(timeout=10) != 0
    finally:
        _stop(first)
    second = _start(command, env)
    try:
        _wait_for(tmp_path, 2)
        assert _reached(tmp_path) == 2, "the ended run left its lock held"
    finally:
        _stop(second)

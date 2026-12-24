# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shipped mirror daemon flags serve a real git mirror, read-only (OMN-28212).

Each declaration is run by a real ``git daemon``: the flags come from the unit or
plist as shipped, with only the mirror directory, listen address and port
replaced, so a test host needs neither systemd nor launchd.
"""

from __future__ import annotations

import os
import plistlib
import shlex
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import (
    scrub_git_location_env,
)

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEMD_UNIT = (
    REPO_ROOT / "docker/runners/systemd/host-mirror/omninode-git-mirror-daemon.service"
)
LAUNCHD_PLIST = (
    REPO_ROOT / "docker/runners/launchd/host-mirror/ai.omninode.git-mirror-daemon.plist"
)


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        env=scrub_git_location_env(os.environ),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _ok(cwd: Path, *args: str) -> str:
    result = _git(cwd, *args)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _systemd_flags() -> list[str]:
    text = SYSTEMD_UNIT.read_text(encoding="utf-8").replace("\\\n", " ")
    line = next(row for row in text.splitlines() if row.startswith("ExecStart="))
    return shlex.split(line.removeprefix("ExecStart="))[1:]


def _launchd_flags() -> list[str]:
    arguments: list[str] = plistlib.loads(LAUNCHD_PLIST.read_bytes())[
        "ProgramArguments"
    ]
    return arguments[arguments.index("daemon") + 1 :]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def _retarget(flags: list[str], root: Path, port: int) -> list[str]:
    replaced = {"--base-path": str(root), "--listen": "127.0.0.1", "--port": str(port)}
    out: list[str] = []
    for flag in flags:
        name, separator, _ = flag.partition("=")
        if separator and name in replaced:
            out.append(f"{name}={replaced[name]}")
        elif flag.startswith("--"):
            out.append(flag)
        else:
            out.append(str(root))
    return out


@contextmanager
def _daemon(flags: list[str], port: int) -> Iterator[None]:
    process = subprocess.Popen(
        ["git", "daemon", *flags],
        env=scrub_git_location_env(os.environ),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            assert process.poll() is None, "git daemon exited at start"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline, "git daemon never listened"
                time.sleep(0.05)
        yield
    finally:
        # `git daemon` is a wrapper with a child, so signal the whole session.
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param(_systemd_flags, id="systemd"),
        pytest.param(_launchd_flags, id="launchd"),
    ],
)
def test_the_declared_daemon_serves_the_mirror_read_only(
    flags: Callable[[], list[str]], tmp_path: Path
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _ok(source, "init", "--quiet", "--initial-branch=dev")
    _ok(
        source,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "commit",
        "--quiet",
        "--no-gpg-sign",
        "--allow-empty",
        "-m",
        "seed",
    )
    root = tmp_path / "git-mirror"
    root.mkdir()
    _ok(root, "clone", "--quiet", "--mirror", str(source), "repo.git")

    port = _free_port()
    url = f"git://127.0.0.1:{port}/repo.git"
    client = tmp_path / "client"
    with _daemon(_retarget(flags(), root, port), port):
        _ok(tmp_path, "clone", "--quiet", url, str(client))
        head = _ok(source, "rev-parse", "HEAD")
        assert _ok(client, "rev-parse", "HEAD") == head

        push = _git(client, "push", url, "HEAD:refs/heads/written")
        assert push.returncode != 0
        archive = _git(client, "archive", f"--remote={url}", "HEAD")
        assert archive.returncode != 0

    assert _git(root / "repo.git", "rev-parse", "refs/heads/written").returncode != 0

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Throwaway CI runners (OMN-22111): one job per container, work folder not a host bind.

Measured 2026-11-30: the runner pools' ``_work`` folders are host bind mounts that
nothing clears, and no entrypoint registers ``--ephemeral``, so h051 runners held
253 GB. These tests pin the declared pieces of the fix:

* the entrypoint registers with ``--ephemeral`` when ``RUNNER_EPHEMERAL=1``, caches no
  credentials, and exits after the one job instead of relaunching a listener;
* the ephemeral pool's compose declaration keeps ``_work`` out of any persistent host
  bind, caches stay bounded host binds, and the container is never restarted in place.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINT = REPO_ROOT / "docker" / "runners" / "entrypoint.sh"
EPHEMERAL_COMPOSE = REPO_ROOT / "docker" / "docker-compose.runners-ephemeral-proof.yml"

pytestmark = pytest.mark.unit


def _exe(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _fakebin(tmp_path: Path) -> str:
    """A no-op chown: the image's `runner` user does not exist where tests run."""
    fb = tmp_path / "fakebin"
    fb.mkdir(exist_ok=True)
    _exe(fb / "chown", "exit 0\n")
    return f"{fb}:{os.environ['PATH']}"


def _run_entrypoint(
    tmp_path: Path, *, ephemeral: bool
) -> tuple[subprocess.CompletedProcess[str], Path]:
    home = tmp_path / "home"
    runner_home = home / "actions-runner"
    runner_home.mkdir(parents=True)
    calls = tmp_path / "calls.log"
    _exe(
        runner_home / "config.sh",
        f'echo "config.sh $*" >> "{calls}"\n'
        'touch "$(dirname "$0")/.runner" "$(dirname "$0")/.credentials"\n',
    )
    # One job, then the listener exits 0 (what an --ephemeral runner does).
    _exe(runner_home / "run.sh", f'echo "run.sh" >> "{calls}"\nexit 0\n')
    env = {
        "PATH": _fakebin(tmp_path),
        "HOME": str(home),
        "RUNNER_USER_HOME": str(home),
        "RUNNER_HOME": str(runner_home),
        "RUNNER_NAME": "t-1",
        "RUNNER_LABELS": "self-hosted,onex-ephemeral-proof",
        "GITHUB_ORG_URL": "https://github.com/OmniNode-ai",
        "RUNNER_TOKEN": "tok-not-a-secret",
        "LOG_FILE": str(tmp_path / "listener.log"),
        "LISTENER_SUPERVISE_INTERVAL": "1",
        "DOCKER_SOCKET_PATH": str(tmp_path / "none.sock"),
    }
    if ephemeral:
        env["RUNNER_EPHEMERAL"] = "1"
    proc = subprocess.run(
        ["bash", str(ENTRYPOINT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    return proc, calls


def test_ephemeral_entrypoint_registers_with_ephemeral_flag(tmp_path: Path) -> None:
    proc, calls = _run_entrypoint(tmp_path, ephemeral=True)
    log = calls.read_text(encoding="utf-8") if calls.exists() else ""
    assert "--ephemeral" in log, (
        f"registration lacks --ephemeral: {log!r}\n{proc.stdout}\n{proc.stderr}"
    )
    assert "tok-not-a-secret" not in log, "token must never reach argv"


def test_ephemeral_entrypoint_exits_after_one_job_without_caching_creds(
    tmp_path: Path,
) -> None:
    proc, calls = _run_entrypoint(tmp_path, ephemeral=True)
    log = calls.read_text(encoding="utf-8")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert log.count("run.sh") == 1, f"listener was relaunched: {log!r}"
    assert not list((tmp_path / "home" / ".runner-creds").glob("*")), (
        "an ephemeral runner is deregistered after its job; cached creds are useless"
    )


def test_persistent_entrypoint_does_not_pass_ephemeral(tmp_path: Path) -> None:
    """Control: without RUNNER_EPHEMERAL the registration is unchanged."""
    home = tmp_path / "home"
    runner_home = home / "actions-runner"
    runner_home.mkdir(parents=True)
    calls = tmp_path / "calls.log"
    _exe(
        runner_home / "config.sh",
        f'echo "config.sh $*" >> "{calls}"\ntouch .runner .credentials\n',
    )
    # Relaunch path: run.sh exits 0 once; the entrypoint sleeps 5 and loops, so stop it after the first run.
    _exe(
        runner_home / "run.sh",
        f'echo "run.sh" >> "{calls}"\nkill -TERM $PPID\nexit 0\n',
    )
    env = {
        "PATH": _fakebin(tmp_path),
        "HOME": str(home),
        "RUNNER_USER_HOME": str(home),
        "RUNNER_HOME": str(runner_home),
        "RUNNER_NAME": "t-1",
        "RUNNER_LABELS": "self-hosted,x",
        "GITHUB_ORG_URL": "https://github.com/OmniNode-ai",
        "RUNNER_TOKEN": "tok-not-a-secret",
        "LOG_FILE": str(tmp_path / "listener.log"),
        "LISTENER_SUPERVISE_INTERVAL": "1",
        "DOCKER_SOCKET_PATH": str(tmp_path / "none.sock"),
    }
    subprocess.run(
        ["bash", str(ENTRYPOINT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    log = calls.read_text(encoding="utf-8")
    assert "config.sh" in log
    assert "--ephemeral" not in log


def _services() -> dict[str, dict]:
    doc = yaml.safe_load(EPHEMERAL_COMPOSE.read_text(encoding="utf-8"))
    return doc["services"]


def test_ephemeral_compose_work_is_not_a_persistent_host_bind() -> None:
    services = _services()
    assert services, "ephemeral compose declares no runner service"
    for name, svc in services.items():
        env = svc["environment"]
        assert str(env["RUNNER_EPHEMERAL"]) == "1", name
        for vol in svc["volumes"]:
            target = vol["target"] if isinstance(vol, dict) else vol.split(":")[1]
            assert not target.endswith("/_work"), f"{name}: _work is mounted ({vol!r})"
            assert not target.endswith("/.runner-creds"), (
                f"{name}: creds volume persists across jobs"
            )
        assert svc.get("restart", "no") in ("no", False), (
            f"{name}: restarts in place, keeping its layer"
        )
        assert svc["labels"]["onex.runner.ephemeral"] == "true", name


def test_ephemeral_compose_caches_are_bounded_host_binds() -> None:
    for name, svc in _services().items():
        caps = svc["labels"].get("onex.runner.cache-cap-gb")
        assert caps is not None and int(caps) > 0, f"{name}: no cache size cap declared"
        cache_targets = [
            v["target"]
            for v in svc["volumes"]
            if isinstance(v, dict)
            and v.get("type") == "bind"
            and "/.cache/" in v["target"]
        ]
        assert any(t.endswith("/.cache/pip") for t in cache_targets), name
        assert any(t.endswith("/.cache/pre-commit") for t in cache_targets), name

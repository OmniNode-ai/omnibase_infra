# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28167: the cached-credentials probe of a token-free roll, run in a real shell.

The handler's own probe script runs under bash with real ``jq`` and ``sha256sum``; only ``docker`` is a
stand-in that records each call. A running runner is asked from inside and no container is created; a runner
that is not running is read through its own image.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
_ROW = next(
    row
    for row in load_runner_fleet_config(FLEET).hosts
    if row.compose_service_prefix is not None
)
RUNNER = f"{_ROW.runner_name_prefix}-1"
SERVICE = f"{_ROW.compose_service_prefix}-1"
LABELS = "self-hosted,linux"
ORG_URL = "https://github.com/example-org"
CREDS = "/opt/runner/.runner-creds"
KEY = hashlib.sha256(f"{LABELS}:{ORG_URL}".encode()).hexdigest()

_DOCKER = r"""#!/usr/bin/env bash
set -eu
printf '%s\n' "$1" >> "$FAKE_ROOT/calls"
case "$1" in
  compose) cat "$FAKE_ROOT/config.json" ;;
  inspect)
    case "$5" in
      *Mounts*) printf 'creds-1 %s\n' "$FAKE_CREDS" ;;
      *State.Status*) printf '%s\n' "$FAKE_STATE" ;;
      *) echo sha256:image ;;
    esac ;;
  exec) test -d "$FAKE_ROOT/inside$5" ;;
  run) test -d "$FAKE_ROOT/volume/${!###/data/}" ;;
  *) exit 2 ;;
esac
"""


class _ShellHost(HandlerRunnerImageRoll):
    """Runs the probe script in a local bash whose ``docker`` is the stand-in."""

    def __init__(self, root: Path, state: str) -> None:
        super().__init__()
        self.root = root
        self.state = state

    def _compose_env(
        self, request: ModelRunnerImageRollRequest, *, signing_key: bool = True
    ) -> str:
        return ""

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = 30,
    ) -> tuple[int, str]:
        env = {
            "HOME": str(self.root / "home"),
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "FAKE_ROOT": str(self.root),
            "FAKE_CREDS": CREDS,
            "FAKE_STATE": self.state,
        }
        done = subprocess.run(
            ["bash", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return done.returncode, done.stdout


def _host(tmp_path: Path, state: str) -> _ShellHost:
    (tmp_path / "home/.omnibase/runners/docker").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin/docker"
    docker.write_text(_DOCKER)
    docker.chmod(0o755)
    environment = {"RUNNER_LABELS": LABELS, "GITHUB_ORG_URL": ORG_URL}
    (tmp_path / "config.json").write_text(
        json.dumps({"services": {SERVICE: {"environment": environment}}})
    )
    return _ShellHost(tmp_path, state)


def _probe(host: _ShellHost) -> None:
    request = ModelRunnerImageRollRequest.model_validate(
        {
            "host": _ROW.host,
            "prefix": _ROW.runner_name_prefix,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "only": RUNNER,
        }
    )
    asyncio.run(host._require_cached_credentials(request, (RUNNER,), ()))


@pytest.mark.parametrize(
    ("state", "entry", "used", "unused"),
    [
        ("running", f"inside{CREDS}/{KEY}", "exec", "run"),
        ("exited", f"volume/{KEY}", "run", "exec"),
    ],
)
def test_cached_entry_is_confirmed_by_the_path_the_state_picks(
    tmp_path: Path, state: str, entry: str, used: str, unused: str
) -> None:
    host = _host(tmp_path, state)
    (tmp_path / entry).mkdir(parents=True)

    _probe(host)

    calls = (tmp_path / "calls").read_text().split()
    assert used in calls
    assert unused not in calls


@pytest.mark.parametrize("state", ["running", "exited"])
def test_missing_entry_refuses(tmp_path: Path, state: str) -> None:
    with pytest.raises(RunnerRollError, match="--token-file"):
        _probe(_host(tmp_path, state))

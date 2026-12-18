# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the real drift read renders a Compose file that requires the fleet signing key.

No handler method is replaced. ``ssh`` is a real executable on PATH that runs the script the handler sends in a real
``bash`` and a real ``jq``; ``docker`` is a shell function the shim exports that behaves as ``docker compose config``
does for a required variable (``${NAME:?...}``): it exits 1 naming the variable when the script has not exported it.
The names the settings store and the installer supply on a real host (the pool settings, the store reader and table
paths) are set by the shim; the signing key is not, so only the drift script's own placeholder can satisfy it.
"""

from __future__ import annotations

import re
import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
POOL = "hp051-ci-runner"
RUNNER = f"{POOL}-1"
COMPOSE = ROOT / "docker/docker-compose.runners-hp051-ci-runner.yml"
SUPPLIED_ELSEWHERE = (
    "GITHUB_ORG_URL",
    "LLM_ENDPOINT_CIDR_ALLOWLIST",
    "UV_HTTP_TIMEOUT",
    "RUNNER_LAB_HOST_TABLE",
    "RUNNER_STORE_READER",
    "RUNNER_STORE_BOOTSTRAP",
)
SSH_SHIM = """#!/bin/bash
while [ "$1" != "--" ]; do shift; done
shift; shift
export HOME="$ONEX_TEST_HOME"
for name in $ONEX_TEST_SUPPLIED; do export "$name=supplied-by-the-host"; done
docker() {
  if [ "$1" = compose ]; then
    for name in $(grep -o '\\${[A-Z0-9_]*:?' "$ONEX_TEST_COMPOSE" | tr -d '${:?' | sort -u); do
      if [ -z "${!name:-}" ]; then
        echo "error while interpolating: required variable $name is missing a value" >&2
        return 1
      fi
    done
    echo '{"services": {"'"$ONEX_TEST_SERVICE"'": {"volumes": [], "tmpfs": [], "environment": {}}}}'
  else
    echo '[{"Mounts": [], "HostConfig": {"Tmpfs": {}}, "Config": {"Env": []}}]'
  fi
}
export -f docker
exec bash -c "$1"
"""


def _host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "home/.omnibase/runners/docker").mkdir(parents=True)
    ssh = bin_dir / "ssh"
    ssh.write_text(SSH_SHIM)
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/local/bin:/usr/bin:/bin")
    monkeypatch.setenv("ONEX_TEST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ONEX_TEST_SUPPLIED", " ".join(SUPPLIED_ELSEWHERE))
    monkeypatch.setenv("ONEX_TEST_COMPOSE", str(COMPOSE))
    monkeypatch.setenv("ONEX_TEST_SERVICE", RUNNER)
    monkeypatch.delenv("LOCAL_LLM_SHARED_SECRET", raising=False)


def _request() -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h051",
            "prefix": POOL,
            "repo_root": ROOT,
            "fleet_config": ROOT / "config/runner_fleet.yaml",
            "token_path": None,
        }
    )


def test_the_pool_compose_requires_the_signing_key() -> None:
    """Positive control: the file the drift read renders declares the key required, so the shim's rule bites."""
    assert re.search(r"\$\{LOCAL_LLM_SHARED_SECRET:\?", COMPOSE.read_text())


@pytest.mark.asyncio
async def test_drift_read_renders_a_compose_file_that_requires_the_signing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(tmp_path, monkeypatch)
    handler = HandlerRunnerImageRoll()
    _, _, token_vars = handler._pool_plan(_request())
    drift = await handler._config_drift(_request(), RUNNER, "container-id", token_vars)
    assert drift == ()

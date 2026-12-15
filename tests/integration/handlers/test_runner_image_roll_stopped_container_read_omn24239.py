# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: the real roll handler reads a stopped runner container through a real ``ssh`` process.

No handler method is replaced: ``ssh`` is a real executable on PATH that answers the ``docker inspect`` read of one
container in the state the test sets, so the handler's own command path, field split and state filter run.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
POOL = "hp053-ci-runner"
RUNNER = f"{POOL}-1"


def _host_with_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(f'#!/bin/sh\necho "cid1 sha256:img {state} {POOL} {RUNNER}"\n')
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")


def _request(tmp_path: Path) -> ModelRunnerImageRollRequest:
    token = tmp_path / "token"
    token.write_text("fixture-token\n")
    token.chmod(0o600)
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h053",
            "prefix": POOL,
            "repo_root": ROOT,
            "fleet_config": ROOT / "config/runner_fleet.yaml",
            "token_path": token,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["exited", "created"])
async def test_stopped_container_is_read_as_stopped_not_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    _host_with_container(tmp_path, monkeypatch, state)
    handler = HandlerRunnerImageRoll()
    request = _request(tmp_path)
    assert await handler._stopped_container(request, RUNNER) == ("cid1", "sha256:img")
    assert await handler._container(request, RUNNER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["running", "paused", "restarting", "dead"])
async def test_other_states_are_never_read_as_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    _host_with_container(tmp_path, monkeypatch, state)
    assert (
        await HandlerRunnerImageRoll()._stopped_container(_request(tmp_path), RUNNER)
        is None
    )

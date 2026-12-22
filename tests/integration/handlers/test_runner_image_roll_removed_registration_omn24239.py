# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24239: a token-free roll of a runner GitHub no longer lists stops before it changes the host.

No handler method is replaced: ``ssh`` is a real executable on PATH that records each call and answers the
cached-credentials probe, and the registry is read from a real snapshot file.
"""

from __future__ import annotations

import json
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


def _ssh_recording_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    calls = tmp_path / "ssh-calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh = bin_dir / "ssh"
    ssh.write_text(
        "#!/bin/sh\n"
        f'case "$*" in\n'
        f"  *onex-cached-credentials-probe*) echo probe >> {calls}; echo cached ;;\n"
        f"  *) echo other >> {calls} ;;\n"
        "esac\n"
    )
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return calls


def _request(
    tmp_path: Path, listed: str, *, dry_run: bool
) -> ModelRunnerImageRollRequest:
    snapshot = tmp_path / "registry.json"
    runners = [{"name": listed, "status": "offline", "busy": False}]
    snapshot.write_text(json.dumps([{"total_count": 1, "runners": runners}]))
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h053",
            "prefix": POOL,
            "only": RUNNER,
            "repo_root": ROOT,
            "fleet_config": ROOT / "config/runner_fleet.yaml",
            "registry_snapshot": str(snapshot),
            "dry_run": dry_run,
        }
    )


@pytest.mark.asyncio
async def test_removed_registration_refuses_after_the_probe_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _ssh_recording_host(tmp_path, monkeypatch)

    result = await HandlerRunnerImageRoll().handle(
        _request(tmp_path, f"{POOL}-2", dry_run=False)
    )

    assert result.success is False
    assert result.error_message is not None
    assert RUNNER in result.error_message
    assert "--token-file" in result.error_message
    assert calls.read_text().split() == ["probe"]


@pytest.mark.asyncio
async def test_listed_offline_runner_is_still_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ssh_recording_host(tmp_path, monkeypatch)

    result = await HandlerRunnerImageRoll().handle(
        _request(tmp_path, RUNNER, dry_run=True)
    )

    assert result.success is True, result.error_message
    assert result.planned == (RUNNER,)

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27551: the real roll handler sends the signing-key read ahead of the render through a real ``ssh`` process.

No handler method is replaced: ``ssh`` is a real executable on PATH that records the script it is given, so the
handler's own command path builds the cached-credentials probe and the read-only drift render, and the recorded
scripts show which of them reads the key from the settings store.
"""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
POOL = "hp051-omnibase-ci-runner"
KEY_READ = POLICY.store_read_fragment((POLICY.signing_key_setting,))


def _recording_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "script.txt"
    ssh = bin_dir / "ssh"
    ssh.write_text(f'#!/bin/sh\nfor last; do :; done\nprintf %s "$last" > {record}\n')
    ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    return record


def _request() -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h051",
            "prefix": POOL,
            "repo_root": ROOT,
            "fleet_config": ROOT / "config/runner_fleet.yaml",
        }
    )


@pytest.mark.asyncio
async def test_the_probe_script_reaches_ssh_with_the_key_read_before_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _recording_ssh(tmp_path, monkeypatch)
    with pytest.raises(
        RunnerRollError
    ):  # the recording ssh confirms no cached credentials
        await HandlerRunnerImageRoll()._require_cached_credentials(
            _request(), (f"{POOL}-1",), ("RUNNER_TOKEN",)
        )
    script = record.read_text()
    assert script.index(KEY_READ) < script.index("config --format json")


def test_the_drift_render_prefix_leaves_the_key_out_and_the_roll_prefix_reads_it() -> (
    None
):
    roll = HandlerRunnerImageRoll()
    assert KEY_READ in roll._compose_env(_request())
    assert POLICY.signing_key_setting not in roll._compose_env(
        _request(), signing_key=False
    )

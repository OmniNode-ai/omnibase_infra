# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-28167: a recreated runner counts only after it wrote to its temporary folder and ran one job.

A roll onto new host folders let the container engine create a missing bind source as root, so the runner user could
not write its temporary folder and every job failed in "Set up runner". The roll read such a runner as done because it
was online. The roll now creates the bind folders the runner writes before it stops the old container, and counts the
new one only after a write as the runner user and one successful job.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_runner_image_roll as module
from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.models.model_runner_tmp_policy import ModelRunnerTmpPolicy
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
_ROW = next(
    row
    for row in load_runner_fleet_config(FLEET).hosts
    if row.compose_service_prefix is not None
)
HOST = _ROW.host
PREFIX = _ROW.runner_name_prefix
RUNNER = f"{PREFIX}-1"
SERVICE = f"{_ROW.compose_service_prefix}-1"
IMAGE_ID = "sha256:newimage"


def _request(tmp_path: Path) -> ModelRunnerImageRollRequest:
    token = tmp_path / "token"
    token.write_text("placeholder-not-a-token\n")
    token.chmod(0o600)
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": HOST,
            "prefix": PREFIX,
            "repo_root": ROOT,
            "fleet_config": FLEET,
            "token_path": token,
            "only": RUNNER,
        }
    )


class _Host:
    """A fake host holding one runner; ``write_rc`` and ``job_rc`` answer the two proofs."""

    def __init__(
        self, *, write_rc: int = 0, job_rc: int = 0, state: str = "exited"
    ) -> None:
        self.state = state
        self.write_rc = write_rc
        self.job_rc = job_rc
        self.recreated = False
        self.recreate_scripts: list[str] = []

    async def _registry(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> tuple[str, bool | None]:
        return ("online", False)

    async def _command(
        self, *argv: str, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        return 0, ""

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = 30,
    ) -> tuple[int, str]:
        if "tar -x" in script:
            return 0, ""
        if "image inspect" in script:
            version, identity = HandlerRunnerImageRoll._image_lock(ROOT)
            return 0, f"{IMAGE_ID} {version} {identity}"
        if "--force-recreate" in script:
            self.recreate_scripts.append(script)
            self.recreated = True
            return 0, ""
        if "config --format json | jq -r" in script:
            return 0, RUNNER
        if "docker inspect --type container --format" in script:
            if self.recreated:
                return 0, f"newid {IMAGE_ID} running {PREFIX} {SERVICE}"
            return 0, f"oldid sha256:oldimage {self.state} {PREFIX} {SERVICE}"
        if "docker exec -u runner" in script:
            return self.write_rc, ""
        if "completed with result: Succeeded" in script:
            return self.job_rc, ""
        if "docker logs" in script:
            return 0, "Listening for Jobs"
        return 0, ""


def _roll(
    host: _Host, request: ModelRunnerImageRollRequest, monkeypatch: pytest.MonkeyPatch
) -> ModelRunnerImageRollResult:
    handler = HandlerRunnerImageRoll()
    for name in ("_registry", "_command", "_remote"):
        monkeypatch.setattr(handler, name, getattr(host, name))
    return asyncio.run(handler.handle(request))


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_POLL_INTERVAL_SECONDS", 0)


def test_bind_folders_are_created_before_the_new_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host()
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    script = host.recreate_scripts[0]
    assert "sudo -n install -d -o 1001" in script
    assert script.index("sudo -n install -d -o 1001") < script.index("up -d")


def test_bind_folders_are_created_before_the_old_runner_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A folder that cannot be made must end the script while the old runner still runs.
    host = _Host(state="running")
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    script = host.recreate_scripts[0]
    stop = 'docker stop -t 0 "$current"'
    assert script.index("sudo -n install -d -o 1001") < script.index(stop)


def test_a_runner_that_cannot_write_its_temp_folder_is_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _roll(_Host(write_rc=1), _request(tmp_path), monkeypatch)
    assert not result.success
    assert result.recreated == ()
    assert "cannot write its temporary folder" in (result.error_message or "")


def test_a_runner_that_ran_no_successful_job_is_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _roll(_Host(job_rc=1), _request(tmp_path), monkeypatch)
    assert not result.success
    assert result.recreated == ()
    assert "no successful job" in (result.error_message or "")


def test_the_preparation_filter_picks_only_the_folders_the_runner_writes() -> None:
    home = "/home/runner"
    binds = {
        "/h/jobtmp": f"{home}/jobtmp",
        "/h/work": f"{home}/actions-runner/_work",
        "/h/pause": f"{home}/.onex-disk-admission-pause",
        "/h/pip": f"{home}/.cache/pip",
        "/h/npm": f"{home}/.npm",
        "/h/env": f"{home}/.omnibase/.env",
        "/var/run/docker.sock": "/var/run/docker.sock",
    }
    document = {
        "services": {
            "svc-1": {
                "environment": {"TMPDIR": f"{home}/jobtmp"},
                "volumes": [
                    {"type": "bind", "source": s, "target": t} for s, t in binds.items()
                ]
                + [{"type": "volume", "source": "creds", "target": f"{home}/.cache/x"}],
            }
        }
    }
    policy = ModelRunnerTmpPolicy()
    done = subprocess.run(
        [
            "jq",
            "-r",
            "--arg",
            "n",
            "svc-1",
            "--arg",
            "tmp_mode",
            policy.mode,
            "--arg",
            "job_mode",
            policy.job_dir_mode,
            "--arg",
            "cache",
            policy.cache_target_pattern,
            module._BIND_FILTER,
        ],
        input=json.dumps(document),
        capture_output=True,
        text=True,
        check=True,
    )
    assert sorted(done.stdout.splitlines()) == [
        "1777\t/h/jobtmp",
        "755\t/h/npm",
        "755\t/h/pause",
        "755\t/h/pip",
        "755\t/h/work",
    ]

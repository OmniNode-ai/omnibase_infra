# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-24239: the image roll recreates a runner whose container is stopped.

Read live on the primary amd64 host: ``hp051-omnibase-ci-runner-4`` sat ``Exited (137)`` for two weeks after an interrupted
roll, so the host drift check read 15 of 16 declared runners running. The roll only accepted a ``running`` container
that read online and not busy in the registry, so it put the stopped one on its retry list on every pass and ended with
"Still busy or unreadable". A stopped container runs no job and GitHub drops a runner that was offline for two weeks, so
it is idle by construction: the roll replaces it without a registry read, with the same token and image as any other.
"""

from __future__ import annotations

import asyncio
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
    """The handler with its process boundaries replaced by a fake host holding one container in ``state``."""

    def __init__(self, state: str, registry: tuple[str, bool | None]) -> None:
        self.state = state
        self.registry = registry
        self.recreated = False
        self.registry_reads_before_recreate = 0
        self.recreate_scripts: list[str] = []

    async def _registry(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> tuple[str, bool | None]:
        if not self.recreated:
            self.registry_reads_before_recreate += 1
        return self.registry if not self.recreated else ("online", False)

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
        if "mktemp -d build." in script:
            return 0, "build.AbCd1234"
        if "image inspect" in script:
            version, identity = HandlerRunnerImageRoll._image_lock(ROOT)
            return 0, f"{IMAGE_ID} {version} {identity}"
        if "config --format json | jq -r" in script:
            return 0, RUNNER
        if "--force-recreate" in script:
            self.recreate_scripts.append(script)
            if self.state in {"exited", "created"}:
                self.recreated = True
            return 0, ""
        if "docker inspect --type container --format" in script:
            if self.recreated:
                return 0, f"newid {IMAGE_ID} running {PREFIX} {SERVICE}"
            return 0, f"oldid sha256:oldimage {self.state} {PREFIX} {SERVICE}"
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


@pytest.mark.parametrize("state", ["exited", "created"])
def test_a_stopped_runner_is_recreated_without_a_registry_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    # The registry has dropped the runner (offline past GitHub's two weeks): the stopped container must still be replaced.
    host = _Host(state, registry=("absent", None))
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    assert result.recreated == (RUNNER,)
    # The one read before the recreate is the roll's access proof ahead of its lock, not a judgment of this runner.
    assert host.registry_reads_before_recreate == 1
    script = host.recreate_scripts[0]
    assert "docker top" not in script
    assert "docker stop" not in script
    assert "Runner.Listener" not in script
    assert "up -d --force-recreate --no-deps" in script


def test_the_stopped_recreate_refuses_a_container_that_started_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host("exited", registry=("absent", None))
    _roll(host, _request(tmp_path), monkeypatch)
    script = host.recreate_scripts[0]
    assert "{{.State.Status}}" in script
    assert (
        f'case "$state" in exited|created) ;; *) exit {module._BUSY} ;; esac' in script
    )
    assert script.index("State.Status") < script.index("up -d")


def test_a_running_busy_runner_is_still_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Failing control: the stopped path must not loosen the check on a running runner.
    host = _Host("running", registry=("online", True))
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert not result.success
    assert result.recreated == ()
    assert "Still busy or unreadable" in (result.error_message or "")
    assert host.recreate_scripts == []


@pytest.mark.parametrize("state", ["dead", "restarting", "paused", "removing"])
def test_a_container_in_any_other_state_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    host = _Host(state, registry=("absent", None))
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert not result.success
    assert result.recreated == ()
    assert host.recreate_scripts == []

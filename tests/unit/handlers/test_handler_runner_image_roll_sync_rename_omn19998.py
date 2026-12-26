# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19998: the secondary rolling path syncs what it rolls, and survives a service rename.

Three defects were read live against the secondary verify host:

1. ``--rolling`` used the compose file already installed on the host and never synced the declared one, so a host
   holding the pre-rename file waited on a service label no container carried ("Still busy or unreadable").
2. The image build staged its inputs with ``rsync -R`` and returned only an exit code: exit 127 (bash cannot find
   the script) named nothing, so the cause was unreadable.
3. The renamed service keeps ``container_name``, so the new container collided with the old one, which carries the
   old service label. The old container must be set aside at the recreate and removed only after the new one is
   read back online.
"""

from __future__ import annotations

import asyncio
import io
import re
import tarfile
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
COMPOSE = f"docker/docker-compose.runners-{PREFIX}.yml"
IMAGE_ID = "sha256:newimage"


def _request(tmp_path: Path, **extra: object) -> ModelRunnerImageRollRequest:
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
            **extra,
        }
    )


class _Host:
    """The handler with its two process boundaries replaced by a recording fake host."""

    def __init__(self, *, legacy_label: bool, build_rc: int = 0) -> None:
        self.events: list[str] = []
        self.remote_scripts: list[str] = []
        self.tar_members: list[list[str]] = []
        self.legacy_label = legacy_label
        self.build_rc = build_rc
        self.recreated = False
        self.image_built = False

    async def _registry(
        self, org: str, name: str, request: ModelRunnerImageRollRequest
    ) -> tuple[str, bool | None]:
        return "online", False

    async def _command(
        self, *argv: str, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        self.events.append("local:" + " ".join(argv[:2]))
        return 0, ""

    async def _remote(
        self,
        host: str,
        script: str,
        *,
        stdin: bytes | None = None,
        timeout: int = 30,
    ) -> tuple[int, str]:
        self.remote_scripts.append(script)
        if "tar -x" in script and stdin is not None:
            with tarfile.open(fileobj=io.BytesIO(stdin)) as archive:
                self.tar_members.append(archive.getnames())
            self.events.append("tar-extract")
            return 0, ""
        if "DockerRootDir" in script:
            return 0, str(500 * 1024 * 1024)
        if "mktemp -d build." in script:
            return 0, "build.AbCd1234"
        if "image inspect" in script:
            if self.image_built:
                version, identity = HandlerRunnerImageRoll._image_lock(ROOT)
                return 0, f"{IMAGE_ID} {version} {identity}"
            return 1, ""
        if "build_runner_image.sh" in script:
            self.events.append("build")
            self.image_built = self.build_rc == 0
            return (
                self.build_rc,
                "bash: scripts/ci/build_runner_image.sh: No such file or directory",
            )
        if "config --format json | jq -r" in script:
            self.events.append("verify-compose")
            return 0, RUNNER
        if "Runner.Listener" in script:
            self.events.append("recreate")
            self.recreated = True
            return 0, ""
        if "docker inspect --type container --format" in script:
            if self.recreated:
                return 0, f"newid {IMAGE_ID} running {PREFIX} {SERVICE}"
            service = RUNNER if self.legacy_label else SERVICE
            return 0, f"oldid sha256:oldimage running {PREFIX} {service}"
        if "docker logs" in script:
            self.events.append("online")
            return 0, "Listening for Jobs"
        if "docker rm" in script:
            self.events.append("remove-old")
            return 0, ""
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


def test_dry_run_names_the_sync_and_the_roll_plan(tmp_path: Path) -> None:
    result = asyncio.run(
        HandlerRunnerImageRoll().handle(_request(tmp_path, dry_run=True))
    )
    assert result.success, result.error_message
    assert result.planned == (RUNNER,)
    assert COMPOSE in result.synced
    assert "docker/runners/entrypoint.sh" in result.synced
    assert all((ROOT / path).is_file() for path in result.synced)


def test_roll_syncs_the_declared_compose_before_it_reads_the_host_compose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(legacy_label=True)
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    assert result.recreated == (RUNNER,)
    assert "tar-extract" in host.events
    assert host.events.index("tar-extract") < host.events.index("verify-compose")
    synced = [name for members in host.tar_members for name in members]
    assert COMPOSE in synced


def test_old_container_is_set_aside_then_removed_only_after_the_new_one_is_online(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(legacy_label=True)
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    recreate = next(s for s in host.remote_scripts if "Runner.Listener" in s)
    assert re.search(r"docker rename .*oldid|docker rename \"\$current\"", recreate)
    assert recreate.index("docker rename") < recreate.index("up -d")
    # A failed `up` puts the old container back under its name and restarts it.
    assert "docker start" in recreate
    assert host.events.index("online") < host.events.index("remove-old")
    removal = next(s for s in host.remote_scripts if "docker rm" in s)
    assert "oldid" in removal


def test_a_container_already_on_the_declared_service_is_not_set_aside_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(legacy_label=False)
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert result.success, result.error_message
    recreate = next(s for s in host.remote_scripts if "Runner.Listener" in s)
    # The rename is conditional on the old service label differing from the declared one.
    assert "old_service" in recreate


def test_build_inputs_are_staged_without_rsync_relative_and_checked_before_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(legacy_label=True)
    _roll(host, _request(tmp_path), monkeypatch)
    assert not any("rsync" in event for event in host.events)
    build = next(s for s in host.remote_scripts if "build_runner_image.sh" in s)
    assert "staged input missing" in build
    assert "scripts/ci/build_runner_image.sh" in build


def test_a_failed_build_carries_the_remote_diagnostic_not_only_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(legacy_label=True, build_rc=127)
    result = _roll(host, _request(tmp_path), monkeypatch)
    assert not result.success
    message = result.error_message or ""
    assert "exit 127" in message
    assert "No such file or directory" in message

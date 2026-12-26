# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: a release bump of the runner image lock reaches the running runners with no hand step.

A bump rewrites ``runner-image.lock.json`` only. The drift reading compared mounts and env, so a runner on the old
image read in sync, and the 15-minute pass asked for ``skip_build=True``, so no roll could build the new image. The
reading now names a runner whose image identity differs from the lock; the pass lets the roll build the image, at low
disk priority and never on a host under the declared free-space floor.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_image_roll_result import (
    ModelRunnerImageRollResult,
)
from omnibase_infra.nodes.node_deploy_runners import runtime_runner_config_drift as cron

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
PREFIX = "hp053-ci-runner"
HOST = "h053"
LOCK = json.loads((ROOT / "docker/runners/runner-image.lock.json").read_text())
FLOOR_GB = json.loads((ROOT / "scripts/disk-watermark-thresholds.json").read_text())[
    "crit_free_gb"
]
KB_PER_GB = 1024 * 1024
CURRENT = f"{LOCK['image_version']} {LOCK['identity_digest']}"
STALE = f"{LOCK['image_version']} {'0' * 32}"


def _request(**fields: object) -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest(
        host=HOST, prefix=PREFIX, repo_root=ROOT, fleet_config=FLEET, **fields
    )


def _report(
    monkeypatch: pytest.MonkeyPatch,
    labels: dict[str, tuple[int, str]],
    mounts: tuple[str, ...] = (),
) -> ModelRunnerImageRollResult:
    handler = HandlerRunnerImageRoll()

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        assert "docker image inspect" in script
        for name, answer in labels.items():
            if script.endswith(f"sha256:{name}"):
                return answer
        return 0, CURRENT

    async def container(_pool: object, name: str) -> tuple[str, str]:
        return f"id-{name}", f"sha256:{name}"

    async def config_drift(*_args: object) -> tuple[str, ...]:
        return mounts

    async def synced(*_args: object) -> None:
        return None

    monkeypatch.setattr(handler, "_remote", remote)
    monkeypatch.setattr(handler, "_sync_declared", synced)
    monkeypatch.setattr(handler, "_converge_lab_host_table", synced)
    monkeypatch.setattr(handler, "_container", container)
    monkeypatch.setattr(handler, "_config_drift", config_drift)
    return asyncio.run(handler.handle(_request(drift_report=True)))


def test_runner_config_drift_image_identity_behind_the_lock_is_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _report(monkeypatch, {f"{PREFIX}-2": (0, STALE)})
    assert result.success is True, result.error_message
    assert result.drifted == (f"{PREFIX}-2=image",)
    assert f"{PREFIX}-1=in-sync" in result.observed


def test_runner_config_drift_image_without_identity_labels_is_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _report(monkeypatch, {f"{PREFIX}-1": (0, " ")}, mounts=("mount:/x",))
    assert result.drifted[0] == f"{PREFIX}-1=image,mount:/x"


def test_runner_config_drift_image_unreadable_is_an_error_not_in_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _report(monkeypatch, {f"{PREFIX}-1": (1, "")})
    assert result.success is False
    assert f"{PREFIX}-1" in (result.error_message or "")


class _Host:
    """A host without the lock's image until a build runs; ``free_kb`` answers the disk read."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handler: HandlerRunnerImageRoll,
        *,
        free_kb: str,
        installed: bool = False,
    ) -> None:
        self.scripts: list[str] = []
        self.built = installed

        async def remote(
            _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
        ) -> tuple[int, str]:
            self.scripts.append(script)
            if "DockerRootDir" in script:
                return (0, free_kb) if free_kb else (1, "")
            if "mktemp -d" in script:
                return 0, "build.abcd1234"
            if "build_runner_image.sh --tag" in script:
                self.built = True
                return 0, ""
            if "docker image inspect" in script:
                return (0, f"sha256:new {CURRENT}") if self.built else (1, "")
            return 0, ""

        async def push(*_args: object) -> None:
            return None

        monkeypatch.setattr(handler, "_remote", remote)
        monkeypatch.setattr(handler, "_push", push)

    def builds(self) -> list[str]:
        return [s for s in self.scripts if "build_runner_image.sh --tag" in s]


def _prepare(handler: HandlerRunnerImageRoll) -> str:
    return asyncio.run(handler._prepare_image(_request(), "test-image"))


def test_runner_config_drift_image_build_runs_once_at_low_disk_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    host = _Host(monkeypatch, handler, free_kb=str((FLOOR_GB + 1) * KB_PER_GB))
    assert _prepare(handler) == "sha256:new"
    assert _prepare(handler) == "sha256:new"
    (build,) = host.builds()
    assert "ionice -c3" in build and "nice -n 19" in build


@pytest.mark.parametrize("free_kb", [str((FLOOR_GB - 1) * KB_PER_GB), "", "n/a"])
def test_runner_config_drift_image_build_refused_over_the_disk_limit(
    monkeypatch: pytest.MonkeyPatch, free_kb: str
) -> None:
    handler = HandlerRunnerImageRoll()
    host = _Host(monkeypatch, handler, free_kb=free_kb)
    with pytest.raises(RunnerRollError, match="disk"):
        _prepare(handler)
    assert host.builds() == []
    assert not [s for s in host.scripts if "mktemp" in s]


def test_runner_config_drift_image_already_installed_reads_no_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    host = _Host(monkeypatch, handler, free_kb="", installed=True)
    assert _prepare(handler) == "sha256:new"
    assert not [s for s in host.scripts if "DockerRootDir" in s]


def test_runner_config_drift_image_pass_lets_the_roll_build_one_runner() -> None:
    requests: list[ModelRunnerImageRollRequest] = []

    class _Handler:
        async def handle(
            self, request: ModelRunnerImageRollRequest
        ) -> ModelRunnerImageRollResult:
            requests.append(request)
            if not request.drift_report:
                return ModelRunnerImageRollResult(success=True)
            drifted = (f"{PREFIX}-1=image",) if request.prefix == PREFIX else ()
            return ModelRunnerImageRollResult(success=True, drifted=drifted)

    args = ["--repo-root", str(ROOT), "--fleet-config", str(FLEET)]
    assert cron.main(args, handler=_Handler(), append_row=lambda _row: None) == 0
    (roll,) = [r for r in requests if not r.drift_report]
    assert roll.skip_build is False
    assert roll.limit == 1
    assert roll.token_path is None

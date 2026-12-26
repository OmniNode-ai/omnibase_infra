# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26105: a per-pool reading of every running runner against the synced Compose, with nothing recreated.

Host drift counts running containers per pool, so a runner created before a Compose change (the store mounts of
OMN-19311) reads healthy for weeks. The reading reuses ``ModelRunnerConfigDriftPolicy`` through the roll's own host read.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import (
    HandlerRunnerImageRoll,
    RunnerRollError,
)
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
PREFIX = "hp053-ci-runner"
HOST = "h053"


def _request(**fields: object) -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest(
        host=HOST,
        prefix=PREFIX,
        repo_root=ROOT,
        fleet_config=FLEET,
        drift_report=True,
        **fields,
    )


class _Pool:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        handler: HandlerRunnerImageRoll,
        *,
        drifted: dict[str, tuple[str, ...]],
        stopped: frozenset[str] = frozenset(),
        unreadable: frozenset[str] = frozenset(),
    ) -> None:
        self.scripts: list[str] = []
        self.drift_reads: list[str] = []

        async def remote(
            _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
        ) -> tuple[int, str]:
            self.scripts.append(script)
            if "docker image inspect" in script:
                return 0, " ".join(HandlerRunnerImageRoll._image_lock(ROOT))
            return 0, ""

        async def container(_pool: object, name: str) -> tuple[str, str] | None:
            return None if name in stopped else (f"id-{name}", "sha256:declared")

        async def stopped_container(_pool: object, name: str) -> tuple[str, str] | None:
            return (f"id-{name}", "sha256:declared") if name in stopped else None

        async def config_drift(
            _pool: object, name: str, _id: str, _vars: tuple[str, ...]
        ) -> tuple[str, ...]:
            self.drift_reads.append(name)
            if name in unreadable:
                raise RunnerRollError(
                    f"{name}: could not read the running configuration."
                )
            return drifted.get(name, ())

        async def synced(*_args: object) -> None:
            self.scripts.append("sync")

        monkeypatch.setattr(handler, "_remote", remote)
        monkeypatch.setattr(handler, "_sync_declared", synced)
        monkeypatch.setattr(handler, "_converge_lab_host_table", synced)
        monkeypatch.setattr(handler, "_container", container)
        monkeypatch.setattr(handler, "_stopped_container", stopped_container)
        monkeypatch.setattr(handler, "_config_drift", config_drift)


def test_drift_report_names_each_runner_whose_mounts_differ_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    pool = _Pool(
        monkeypatch,
        handler,
        drifted={"hp053-ci-runner-2": ("mount:/store/reader", "mount:/store/env")},
    )
    result = asyncio.run(handler.handle(_request()))
    assert result.success is True, result.error_message
    assert result.drifted == ("hp053-ci-runner-2=mount:/store/reader,mount:/store/env",)
    assert result.recreated == ()
    assert "hp053-ci-runner-1=in-sync" in result.observed
    assert "hp053-ci-runner-2=mount:/store/reader,mount:/store/env" in result.observed
    # Nothing recreates, stops or removes a container, and no registration token or registry is read.
    for script in pool.scripts:
        for write in ("--force-recreate", "docker stop", "docker rm ", "docker rename"):
            assert write not in script


def test_drift_report_reads_a_stopped_runner_as_drifted_without_probing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    pool = _Pool(
        monkeypatch, handler, drifted={}, stopped=frozenset({"hp053-ci-runner-3"})
    )
    result = asyncio.run(handler.handle(_request()))
    assert result.drifted == ("hp053-ci-runner-3=stopped",)
    assert "hp053-ci-runner-3" not in pool.drift_reads


def test_drift_report_in_sync_pool_reports_nothing_drifted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    _Pool(monkeypatch, handler, drifted={})
    result = asyncio.run(handler.handle(_request()))
    assert result.success is True
    assert result.drifted == ()


def test_drift_report_unreadable_runner_is_an_error_not_in_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = HandlerRunnerImageRoll()
    _Pool(monkeypatch, handler, drifted={}, unreadable=frozenset({"hp053-ci-runner-1"}))
    result = asyncio.run(handler.handle(_request()))
    assert result.success is False
    assert "hp053-ci-runner-1" in (result.error_message or "")

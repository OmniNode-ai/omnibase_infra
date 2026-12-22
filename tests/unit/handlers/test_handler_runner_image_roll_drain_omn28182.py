# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28182: the roll drains a runner before it stops it, and can wait for the gap between two jobs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_runner_image_roll as module
from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config/runner_fleet.yaml"
_ROW = next(
    r for r in load_runner_fleet_config(FLEET).hosts if r.compose_service_prefix
)
RUNNER = f"{_ROW.runner_name_prefix}-1"
CONTAINER = ("0123456789abcdef", "sha256:old")


def _request(drain_wait_seconds: int) -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest(
        host=_ROW.host,
        prefix=_ROW.runner_name_prefix,
        repo_root=ROOT,
        fleet_config=FLEET,
        drain_wait_seconds=drain_wait_seconds,
    )


def _recreate(
    monkeypatch: pytest.MonkeyPatch, request: ModelRunnerImageRollRequest, rc: int = 0
) -> tuple[bool, str, int]:
    seen: list[tuple[str, int]] = []

    async def remote(
        host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        seen.append((script, timeout))
        return rc, ""

    handler = HandlerRunnerImageRoll()
    monkeypatch.setattr(handler, "_remote", remote)
    done = asyncio.run(
        handler._recreate(request, RUNNER, CONTAINER[0], b"", "image:v1", ())
    )
    return done, *seen[0]


def test_the_stop_follows_the_drain_and_has_no_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done, script, _ = _recreate(monkeypatch, _request(0))
    assert done
    drain = script.index('docker exec -i "$current" python3 -I - 0 <<')
    assert drain < script.index('docker stop -t 0 "$current"') < script.index("up -d")
    # A stop with a grace leaves the listener time to take a job.
    assert "docker stop -t 30" not in script


def test_a_runner_that_stays_busy_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    done, _, _ = _recreate(monkeypatch, _request(0), rc=module._BUSY)
    assert not done


def test_drain_wait_reaches_the_runner_and_the_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, script, timeout = _recreate(monkeypatch, _request(900))
    assert "python3 -I - 900 <<" in script
    assert timeout > 900


@pytest.mark.parametrize(
    ("wait", "registry", "taken"),
    [
        (0, ("online", False), True),
        (0, ("online", True), False),
        (900, ("online", True), True),
        # An unread busy state and an offline runner are refused with a wait too.
        (900, ("online", None), False),
        (900, ("offline", False), False),
    ],
)
def test_drain_wait_takes_a_busy_runner(
    monkeypatch: pytest.MonkeyPatch,
    wait: int,
    registry: tuple[str, bool | None],
    taken: bool,
) -> None:
    handler = HandlerRunnerImageRoll()

    async def container(*_: object) -> tuple[str, str]:
        return CONTAINER

    async def read(*_: object) -> tuple[str, bool | None]:
        return registry

    monkeypatch.setattr(handler, "_container", container)
    monkeypatch.setattr(handler, "_registry", read)
    found = asyncio.run(handler._idle_container(_request(wait), RUNNER, "org"))
    assert (found is not None) is taken

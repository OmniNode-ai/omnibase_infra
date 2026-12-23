# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 check selects the bus lane access and runs without blocking the loop (OMN-28024).

Ticket: OMN-28024
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.contracts.contract_c28_lane_settings import c28_lane_settings
from omnibase_infra.handlers import _probe_record_runner as runner_module
from omnibase_infra.handlers import handler_c28_consumer_flow as handler_module
from omnibase_infra.handlers._c28_bus_observer import (
    ConsumerFlowBusObserver,
)
from omnibase_infra.handlers.handler_c28_consumer_flow import (
    HandlerC28ConsumerFlow,
    _probe_argv,
)
from omnibase_infra.models.model_c28_consumer_flow_request import (
    ModelC28ConsumerFlowRequest,
)
from omnibase_infra.models.model_c28_lane_observation import ModelC28LaneObservation
from omnibase_infra.models.model_c28_lane_readers import ModelC28LaneReaders
from omnibase_infra.models.model_c28_lane_request import ModelC28LaneRequest
from omnibase_infra.protocols.protocol_c28_bus_reader import ProtocolC28BusReader
from omnibase_infra.protocols.protocol_c28_exposure_reader import (
    ProtocolC28ExposureReader,
)
from omnibase_infra.protocols.protocol_c28_live_groups_reader import (
    ProtocolC28LiveGroupsReader,
)

pytestmark = pytest.mark.unit


def _request(
    *,
    compose_project: str = "omnibase-infra-sample",
    lane_access: Literal["docker", "bus"] = "bus",
    replay_path: str = "",
    timeout_seconds: float = 30.0,
) -> ModelC28ConsumerFlowRequest:
    return ModelC28ConsumerFlowRequest(
        compose_project=compose_project,
        base_url="http://lane.invalid:1",
        lane_access=lane_access,
        replay_path=replay_path,
        timeout_seconds=timeout_seconds,
    )


class _Nothing(
    ProtocolC28BusReader, ProtocolC28ExposureReader, ProtocolC28LiveGroupsReader
):
    """A reader the handler never calls: the target below answers for the lane."""

    def high_watermarks(self, topic: str) -> dict[int, int]:
        raise AssertionError("the bus must not be read in this test")

    def newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        raise AssertionError("the bus must not be read in this test")

    def publish(self, topic: str, value: bytes, headers: Mapping[str, str]) -> int:
        raise AssertionError("the bus must not be written in this test")

    def values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        raise AssertionError("the bus must not be read in this test")

    def get_json(self, url: str, timeout_seconds: float) -> object:
        raise AssertionError("the exposure must not be read in this test")

    def live_groups(self) -> list[str]:
        raise AssertionError("the database must not be read in this test")


_READERS = ModelC28LaneReaders(
    bus=_Nothing(),
    exposure=_Nothing(),
    groups=_Nothing(),
    settings=c28_lane_settings(),
)


class _Target(ConsumerFlowBusObserver):
    """A bus target whose observation is a fixed unreadable lane."""

    def __init__(self, *, delay: float = 0.0) -> None:
        super().__init__(readers=_READERS)
        self.delay = delay
        self.asked: list[ModelC28LaneRequest] = []

    async def observe(self, request: ModelC28LaneRequest) -> ModelC28LaneObservation:
        self.asked.append(request)
        await asyncio.sleep(self.delay)
        return ModelC28LaneObservation(read_ok=False, read_error="bus refused")


def _install(monkeypatch: pytest.MonkeyPatch, target: _Target) -> _Target:
    monkeypatch.setattr(
        handler_module, "ConsumerFlowBusObserver", lambda readers, access: target
    )

    async def readers(_container: object, _access: object) -> ModelC28LaneReaders:
        return _READERS

    monkeypatch.setattr(handler_module, "resolve_c28_lane_readers", readers)
    return target


def test_the_default_lane_access_is_bus() -> None:
    assert _request().lane_access == "bus"


def test_a_bus_check_reads_the_lane_in_process_and_runs_no_probe_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_: object, **__: object) -> None:
        raise AssertionError("the bus access must not run the probe script")

    monkeypatch.setattr(runner_module.subprocess, "run", forbidden)
    target = _install(monkeypatch, _Target())

    result = asyncio.run(
        HandlerC28ConsumerFlow(ModelONEXContainer()).handle(_request())
    )

    assert result.outcome == "could_not_run"
    assert "bus refused" in (result.error_message or "")
    assert [r.compose_project for r in target.asked] == ["omnibase-infra-sample"]


def test_a_project_that_names_no_lane_is_could_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _Target())
    result = asyncio.run(
        HandlerC28ConsumerFlow(ModelONEXContainer()).handle(
            _request(compose_project="elsewhere")
        )
    )

    assert result.outcome == "could_not_run"
    assert result.success is False


def test_a_bus_check_that_outlives_its_budget_is_could_not_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, _Target(delay=1.0))
    result = asyncio.run(
        HandlerC28ConsumerFlow(ModelONEXContainer()).handle(
            _request(timeout_seconds=0.05)
        )
    )

    assert result.outcome == "could_not_run"
    assert "did not finish" in (result.error_message or "")


def test_docker_access_runs_the_probe_script_with_its_docker_binary() -> None:
    argv = _probe_argv(_request(lane_access="docker"))

    assert argv[argv.index("--docker-bin") + 1] == "docker"


def _fake_run(record: dict[str, object], delay: float = 0.0):
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        Path(argv[argv.index("--record") + 1]).write_text(json.dumps(record), "utf-8")
        if delay:
            time.sleep(delay)
        return subprocess.CompletedProcess(argv, 0, "", "")

    return run


def test_a_replay_runs_the_probe_script_and_reads_its_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner_module.subprocess, "run", _fake_run({"verdict": "pass", "detail": "ok"})
    )

    result = asyncio.run(
        HandlerC28ConsumerFlow(ModelONEXContainer()).handle(
            _request(replay_path="observation.json")
        )
    )

    assert result.outcome == "pass"


def test_a_running_probe_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner_module.subprocess,
        "run",
        _fake_run({"verdict": "pass", "detail": "ok"}, delay=0.5),
    )

    async def scenario() -> int:
        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        beat = asyncio.create_task(heartbeat())
        await HandlerC28ConsumerFlow(ModelONEXContainer()).handle(
            _request(lane_access="docker")
        )
        beat.cancel()
        return ticks

    assert asyncio.run(scenario()) >= 5

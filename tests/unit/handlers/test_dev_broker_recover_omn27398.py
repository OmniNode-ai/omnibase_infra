# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A saturated dev broker is recovered by a local trigger, not a bus publish (OMN-27398).

Run with ``-k broker_recover``. The class: on 2026-12-11 the dev broker healthcheck read
NOT_READY (group_not_synced) with a 1277-task queue, and the only broker path, a ``scope=core``
deploy agent command, needed a working publish. The idle tick now reads a trigger file in the
agent's state directory, restarts the dev broker container, waits for its health and refuses
any lane but dev with a typed error.
"""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_dev_broker_recover import (
    DevBrokerRecoverNotHealthyError,
    DevBrokerRecoverRefusedError,
    HandlerDevBrokerRecover,
)
from omnibase_infra.models.model_dev_broker_recover_request import (
    ModelDevBrokerRecoverRequest,
)
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as runtime,
)

pytestmark = pytest.mark.unit

NODE = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_deploy_job_reading_effect"
)
SETTINGS: dict[str, Any] = yaml.safe_load((NODE / "contract.yaml").read_text())[
    "settings"
]
CONTAINER = SETTINGS["dev_broker_container"]


class _Docker:
    """A docker seam: ``restart`` is recorded, ``inspect`` walks a health script."""

    def __init__(self, health: list[str]) -> None:
        self.health = list(health)
        self.calls: list[list[str]] = []

    def __call__(
        self, cmd: list[str], timeout: int
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        if cmd[:2] == ["docker", "restart"]:
            return subprocess.CompletedProcess(cmd, 0, f"{cmd[-1]}\n", "")
        status = self.health.pop(0) if len(self.health) > 1 else self.health[0]
        return subprocess.CompletedProcess(cmd, 0, f"{status}\n", "")


def _handler(docker: _Docker, step: float = 5.0) -> HandlerDevBrokerRecover:
    clock = iter(float(i) * step for i in range(10_000))
    return HandlerDevBrokerRecover(
        settings=SETTINGS,
        run=docker,
        sleep=lambda _s: None,
        now=lambda: next(clock),
    )


def _request(lane: str = "dev") -> ModelDevBrokerRecoverRequest:
    return ModelDevBrokerRecoverRequest(runtime_lane=lane, requested_by="operator")


def test_broker_recover_restarts_dev_broker_and_waits_for_health() -> None:
    docker = _Docker(["starting", "starting", "healthy"])

    result = _handler(docker).handle(_request())

    assert docker.calls[0] == ["docker", "restart", CONTAINER]
    assert [c[1] for c in docker.calls[1:]] == ["inspect"] * 3
    assert (result.container, result.health) == (CONTAINER, "healthy")


def test_broker_recover_not_healthy_in_time_is_a_typed_error() -> None:
    with pytest.raises(DevBrokerRecoverNotHealthyError):
        _handler(_Docker(["unhealthy"]), step=100.0).handle(_request())


@pytest.mark.parametrize("lane", ["prod", "staging"])
def test_broker_recover_refuses_non_dev(lane: str) -> None:
    docker = _Docker(["healthy"])

    with pytest.raises(DevBrokerRecoverRefusedError):
        _handler(docker).handle(_request(lane))

    assert docker.calls == []  # nothing was restarted


def _tick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    docker: _Docker,
    trigger: dict[str, str],
) -> dict[str, Any]:
    monkeypatch.setattr(
        runtime, "_agent", lambda: types.SimpleNamespace(STATE_DIR=tmp_path)
    )
    monkeypatch.setattr(runtime, "_idle_settings", lambda: SETTINGS)
    handler_mod = runtime._load("handlers/handler_dev_broker_recover.py")
    monkeypatch.setattr(handler_mod, "_docker", docker)
    monkeypatch.setattr(
        handler_mod.HandlerDevBrokerRecover.__init__,
        "__kwdefaults__",
        {"run": docker, "sleep": lambda _s: None, "now": _Clock()},
    )
    (tmp_path / SETTINGS["broker_recover_trigger_file"]).write_text(json.dumps(trigger))
    runtime.check_broker_recover()
    assert not (tmp_path / SETTINGS["broker_recover_trigger_file"]).exists()
    record: dict[str, Any] = json.loads(
        (tmp_path / SETTINGS["broker_recover_result_file"]).read_text()
    )
    return record


class _Clock:
    def __init__(self) -> None:
        self.t = -5.0

    def __call__(self) -> float:
        self.t += 5.0
        return self.t


def test_broker_recover_idle_tick_runs_the_local_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = _Docker(["healthy"])

    record = _tick(
        tmp_path, monkeypatch, docker, {"runtime_lane": "dev", "requested_by": "unit"}
    )

    assert docker.calls[0] == ["docker", "restart", CONTAINER]
    assert (record["outcome"], record["health"]) == ("recovered", "healthy")


def test_broker_recover_idle_tick_records_a_prod_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = _Docker(["healthy"])

    record = _tick(
        tmp_path, monkeypatch, docker, {"runtime_lane": "prod", "requested_by": "unit"}
    )

    assert docker.calls == []
    assert record["outcome"] == "refused"


def test_broker_recover_no_trigger_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        runtime, "_agent", lambda: types.SimpleNamespace(STATE_DIR=tmp_path)
    )
    monkeypatch.setattr(runtime, "_idle_settings", lambda: SETTINGS)

    assert runtime.check_broker_recover() is None
    assert not (tmp_path / SETTINGS["broker_recover_result_file"]).exists()


def test_broker_recover_is_called_by_the_idle_tick_entry() -> None:
    import ast

    tree = ast.parse((NODE / "runtime_deploy_job_reading.py").read_text())
    entry = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "check_pin"
    )
    called = {
        n.func.id
        for n in ast.walk(entry)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert SETTINGS["operation_callers"]["recover_dev_broker"] in called


def test_broker_recover_unit_writes_the_dev_trigger_only() -> None:
    unit = (
        Path(__file__).resolve().parents[3]
        / "scripts/deploy-agent/deploy/deploy-agent-dev-broker-recover.service"
    ).read_text()
    exec_start = unit.split("ExecStart=")[1]
    assert "Type=oneshot" in unit
    assert SETTINGS["broker_recover_trigger_file"] in exec_start
    assert "jobs-dev" in exec_start
    assert "prod" not in exec_start

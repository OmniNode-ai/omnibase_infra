# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109 AC4: a dev recreate does not cut the runtime's shutdown drain short.

The kernel drains the bus, up to the bound the settings store holds, before it
stops the runtime. Compose kills a container ``stop_grace_period`` after SIGTERM,
so a stored bound longer than that grace was cut off by the recreate. The deploy
agent now asks the running runtime for the stored bound and gives the recreate
that long plus the declared grace. These tests run the real ``_compose_up``, and
(AC2) the other dev paths that replace a running runtime.
"""

from __future__ import annotations

import runpy
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane, Phase, PhaseStatus, Scope
from deploy_agent.executor import DeployExecutor

from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)

pytestmark = pytest.mark.unit

_GRACE = 90
_BUDGET = 600


def _noop(phase: Phase, status: PhaseStatus) -> None:
    return None


class _UpSeenError(Exception):
    """Raised by the fake runner once it has recorded the compose-up argv."""


@pytest.fixture
def compose_file(tmp_path: Path) -> Path:
    path = tmp_path / "compose.yml"
    path.write_text(
        "services:\n"
        f"  omninode-runtime:\n    stop_grace_period: {_GRACE}s\n"
        "  runtime-effects:\n    stop_grace_period: 1m\n"
    )
    return path


def _recreate(
    compose_file: Path,
    *,
    read_stdout: str,
    read_returncode: int = 0,
    lane: EnumRuntimeLane = EnumRuntimeLane.DEV,
    build: bool = False,
) -> tuple[list[str], int, list[list[str]]]:
    """Run ``_compose_up``; return the up argv, its ceiling and the store reads."""
    ups: list[tuple[list[str], int]] = []
    reads: list[list[str]] = []

    def _fake_run(cmd: list[str], timeout: int = 0, **_: Any) -> Any:
        if cmd[:2] == ["docker", "exec"]:
            reads.append(list(cmd))
            return subprocess.CompletedProcess(cmd, read_returncode, read_stdout, "")
        if "up" in cmd:
            ups.append((list(cmd), timeout))
            raise _UpSeenError
        return subprocess.CompletedProcess(cmd, 0, "", "")

    budget = type(
        "Budget",
        (),
        {"timeout_seconds": _BUDGET, "describe": staticmethod(lambda: "test")},
    )
    real_config = executor_mod.lane_config_for

    def _config(which: EnumRuntimeLane) -> Any:
        return real_config(which).model_copy(
            update={"compose_files": (str(compose_file),)}
        )

    executor = DeployExecutor()
    with (
        patch.object(executor_mod, "_run", _fake_run),
        patch.object(executor_mod, "lane_config_for", _config),
        patch.object(executor_mod, "_compose_env", lambda *a, **k: {}),
        patch.object(executor_mod, "finish_recreate_renames", lambda lane: []),
        patch.object(executor_mod, "preflight_dev_images", lambda *a, **k: None),
        patch.object(executor_mod, "runtime_compose_up_budget", lambda *a: budget),
        patch.object(executor_mod, "runtime_health_probe_budget", lambda *a: _BUDGET),
        patch.object(executor, "_ensure_runtime_migrations_ready"),
        patch.object(executor, "rerun_changed_oneshots", return_value=[]),
        patch.object(executor, "_retire_folded_dev_services"),
        patch.object(executor, "_record_compose_invocation"),
        pytest.raises(_UpSeenError),
    ):
        executor._compose_up(
            Phase.RUNTIME,
            Scope.RUNTIME,
            ["omninode-runtime"],
            _noop,
            lane=lane,
            build=build,
        )
    ((cmd, ceiling),) = ups
    return cmd, ceiling, reads


@pytest.mark.parametrize("build", [False, True], ids=["one-up", "rolling"])
def test_dev_redeploy_drains_inflight_up_to_the_stored_bound(
    compose_file: Path, build: bool
) -> None:
    cmd, ceiling, reads = _recreate(
        compose_file, read_stdout="drain_seconds=240.0\n", build=build
    )

    assert cmd[cmd.index("--timeout") + 1] == str(240 + _GRACE)
    assert cmd.index("up") < cmd.index("--timeout") < cmd.index("omninode-runtime")
    # The agent's own ceiling on the command must not end it while it drains.
    assert ceiling >= _BUDGET + 240 + _GRACE
    assert len(reads) == 1


@pytest.mark.parametrize(
    ("stdout", "returncode"),
    [("drain_seconds=\n", 0), ("", 1), ("drain_seconds=junk\n", 0)],
    ids=["no-record", "runtime-not-answering", "unreadable"],
)
def test_dev_redeploy_drains_inflight_on_the_declared_grace_without_a_record(
    compose_file: Path, stdout: str, returncode: int
) -> None:
    cmd, ceiling, _ = _recreate(
        compose_file, read_stdout=stdout, read_returncode=returncode
    )

    assert "--timeout" not in cmd
    assert ceiling == _BUDGET


def test_dev_redeploy_drains_inflight_leaves_other_lanes_alone(
    compose_file: Path,
) -> None:
    cmd, _, reads = _recreate(
        compose_file,
        read_stdout="drain_seconds=240.0\n",
        lane=EnumRuntimeLane.STABILITY_TEST,
    )

    assert "--timeout" not in cmd
    assert reads == []


@pytest.mark.parametrize(
    ("services", "drain_seconds", "expected"),
    [
        (["runtime-effects"], 240.0, 240 + 60),
        (["runtime-effects", "omninode-runtime"], 0.5, 1 + _GRACE),
        ([], 240.0, 240 + _GRACE),
    ],
    ids=["its-own-grace", "longest-of-the-named", "whole-profile"],
)
def test_the_stop_timeout_is_the_bound_on_top_of_the_longest_declared_grace(
    compose_file: Path, services: list[str], drain_seconds: float, expected: int
) -> None:
    guard = executor_mod.load_dev_boot_guard("handler_recreate_stop_drain")
    real_config = executor_mod.lane_config_for
    config = real_config(EnumRuntimeLane.DEV).model_copy(
        update={"compose_files": (str(compose_file),)}
    )
    with patch.object(executor_mod, "lane_config_for", lambda lane: config):
        stop = guard.HandlerRecreateStopDrain().drain_stop_timeout(
            ["docker", "compose", "up", "-d", *services],
            drain_seconds,
            lane=EnumRuntimeLane.DEV,
            execution=executor_mod,
        )

    assert stop == expected


def test_the_read_script_prints_the_record_the_bus_reads(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def _read(cls: type, *_: object, **__: object) -> ModelShutdownDrainSetting:
        return ModelShutdownDrainSetting(drain_seconds=240.0)

    monkeypatch.setattr(ModelShutdownDrainSetting, "read", classmethod(_read))

    script = tmp_path / "read_drain.py"
    module = executor_mod.load_dev_boot_guard("handler_recreate_stop_drain")
    script.write_text(module.STORED_DRAIN_READ_SCRIPT)
    runpy.run_path(str(script))

    assert capsys.readouterr().out == "drain_seconds=240.0\n"


# --- AC2: the replacements that are not the roll itself ----------------------


def _drain_runner(
    ups: list[tuple[list[str], int]], *, record: str = "drain_seconds=240.0\n"
) -> Any:
    def _fake_run(cmd: list[str], timeout: int = 0, **_: Any) -> Any:
        if cmd[:2] == ["docker", "exec"]:
            return subprocess.CompletedProcess(cmd, 0, record, "")
        if "inspect" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "running unhealthy 25", "")
        if "up" in cmd or "restart" in cmd:
            ups.append((list(cmd), timeout))
            raise _UpSeenError
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _fake_run


def _dev_config(compose_file: Path) -> Any:
    config = executor_mod.lane_config_for(EnumRuntimeLane.DEV).model_copy(
        update={"compose_files": (str(compose_file),)}
    )
    return lambda lane: config


def test_dev_redeploy_drains_inflight_before_the_failed_verify_force_recreate(
    compose_file: Path,
) -> None:
    ups: list[tuple[list[str], int]] = []
    executor = DeployExecutor()
    with (
        patch.object(executor_mod, "_run", _drain_runner(ups)),
        patch.object(executor_mod, "lane_config_for", _dev_config(compose_file)),
        patch.object(executor_mod, "_compose_env", lambda *a, **k: {}),
        patch.object(executor_mod, "_runtime_health_helper", lambda *a: "unhealthy"),
        patch.object(executor_mod, "runtime_health_probe_budget", lambda *a: _BUDGET),
        patch.object(executor, "_compose_service_container", lambda *a: "c1"),
        pytest.raises(_UpSeenError),
    ):
        executor._force_recreate_and_reverify(
            lane=EnumRuntimeLane.DEV,
            service="omninode-runtime",
            port=8085,
            failed=Mock(endpoint="http://runtime/health"),
            timed_out=None,
        )

    ((cmd, ceiling),) = ups
    assert cmd[cmd.index("--timeout") + 1] == str(240 + _GRACE)
    assert ceiling == executor_mod.VERIFY_RECREATE_TIMEOUT_SECONDS + 240 + _GRACE


def test_dev_redeploy_drains_inflight_before_a_wedged_runtime_restart(
    compose_file: Path,
) -> None:
    ups: list[tuple[list[str], int]] = []
    guard = executor_mod.load_dev_boot_guard("handler_dev_boot_guard")
    with (
        patch.object(executor_mod, "_run", _drain_runner(ups)),
        patch.object(executor_mod, "lane_config_for", _dev_config(compose_file)),
        pytest.raises(_UpSeenError),
    ):
        guard.restart_if_wedged("c1", 100, execution=executor_mod)

    ((cmd, ceiling),) = ups
    assert cmd == ["docker", "restart", "--time", str(240 + _GRACE), "c1"]
    assert ceiling == 100 + 240 + _GRACE


def test_dev_redeploy_drains_inflight_before_the_boot_guard_restore(
    compose_file: Path, tmp_path: Path
) -> None:
    ups: list[tuple[list[str], int]] = []
    guard_mod = executor_mod.load_dev_boot_guard("handler_dev_boot_guard")
    guard = object.__new__(guard_mod.HandlerDevBootGuard)
    guard.execution = executor_mod
    guard.root = tmp_path
    guard.services = ["omninode-runtime"]
    guard.point = Mock(current=Mock(images={}, compose={}, project="p"))
    with (
        patch.object(executor_mod, "_run", _drain_runner(ups)),
        patch.object(executor_mod, "lane_config_for", _dev_config(compose_file)),
        patch.object(executor_mod, "_atomic_write_private_json", lambda *a: None),
        patch.object(guard_mod, "_refuse_cross_fold_pairing", lambda *a: None),
        pytest.raises(_UpSeenError),
    ):
        guard._restore()

    ((cmd, ceiling),) = ups
    assert cmd[cmd.index("--timeout") + 1] == str(240 + _GRACE)
    assert ceiling == executor_mod.VERIFY_RECREATE_TIMEOUT_SECONDS + 240 + _GRACE


def test_dev_redeploy_drains_inflight_before_a_member_recreate(
    compose_file: Path,
) -> None:
    ups: list[tuple[list[str], int]] = []
    member = executor_mod.load_dev_boot_guard(
        "nodes.node_dev_member_redeploy_effect.runtime_dev_member_redeploy"
    )
    with pytest.raises(_UpSeenError):
        member.redeploy_member(
            Mock(runtime_lane=EnumRuntimeLane.DEV, member="h1"),
            members={"h1": {"hostname": "0-h1", "nodes": ["n"], "store_keys": {}}},
            agent_host="h1",
            agent_env={"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"},
            build_image=lambda: "sha256:x",
            store_env=lambda row: {},
            run=_drain_runner(ups),
            compose_file=compose_file,
        )

    ((cmd, ceiling),) = ups
    assert cmd[cmd.index("--timeout") + 1] == str(240 + _GRACE)
    assert ceiling == member.DOCKER_SECONDS + 240 + _GRACE

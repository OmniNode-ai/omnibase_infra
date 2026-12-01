# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The integration refresh takes the lane's store-held settings, SLACK_CHANNEL_ID first (OMN-19998).

The stability runtime's consumer_flow_stall_alert_effect is dropped by discovery when
SLACK_CHANNEL_ID is absent from its container. The dev lane gets the name from its host
settings; the integration recreate sourced only the operator env file, which holds none.
The recreate now reads each name from the lane's store and exports it, refusing by name
before any container is touched when the store lacks it.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from omnibase_infra.handlers import handler_stability_integration_refresh as module
from omnibase_infra.handlers.handler_stability_integration_refresh import (
    _RECREATE_SH,
    DockerStabilityIntegrationHost,
)

pytestmark = pytest.mark.unit

_CHANNEL = "C0LANEVALUE"


class _Store:
    def __init__(self, held: dict[str, str]) -> None:
        self._held = held
        self.writes: list[str] = []

    async def get_secret(self, name: str) -> str | None:
        return self._held.get(name)

    async def set_secret(self, name: str, value: str) -> bool:
        self.writes.append(name)
        return True


def _host(tmp_path: Path) -> DockerStabilityIntegrationHost:
    return DockerStabilityIntegrationHost(
        registry_root=tmp_path / "registry",
        infra_checkout=tmp_path / "infra",
        work_dir=tmp_path / "work",
        operator_env_file=tmp_path / "operator.env",
        health_timeout_seconds=5.0,
        lane_declaration_dir=tmp_path / "config" / "lab",
        lane_overlay_dir=tmp_path / "config" / "lab" / "lane-overlays",
        lane_settings=dict,
        base_env=os.environ,
    )


def test_the_lane_settings_include_the_slack_channel() -> None:
    assert "SLACK_CHANNEL_ID" in module.LANE_SETTING_NAMES


def test_read_lane_settings_returns_held_values_and_writes_nothing() -> None:
    store = _Store({"SLACK_CHANNEL_ID": _CHANNEL})
    values = asyncio.run(module.read_lane_settings(("SLACK_CHANNEL_ID",), store))
    assert values == {"SLACK_CHANNEL_ID": _CHANNEL}
    assert store.writes == []


def test_read_lane_settings_refuses_an_absent_name_without_generating_it() -> None:
    store = _Store({})
    with pytest.raises(RuntimeError, match="SLACK_CHANNEL_ID") as raised:
        asyncio.run(module.read_lane_settings(("SLACK_CHANNEL_ID",), store))
    assert store.writes == []
    assert _CHANNEL not in str(raised.value)


def _recreate(tmp_path: Path, operator_env: str, extra: dict[str, str]) -> str:
    infra = tmp_path / "infra"
    (infra / "docker").mkdir(parents=True)
    (infra / "docker" / "runtime-policy.env").write_text("X=1\n", encoding="utf-8")
    operator = tmp_path / "operator.env"
    operator.write_text(operator_env, encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    shim = bindir / "docker"
    shim.write_text('#!/bin/sh\nprintf "%s" "$SLACK_CHANNEL_ID"\n', encoding="utf-8")
    shim.chmod(0o755)
    done = subprocess.run(
        [
            "bash",
            "-c",
            _RECREATE_SH,
            "recreate",
            str(infra),
            str(operator),
            "/o",
            "/d",
            "up",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", **extra},
    )
    return done.stdout


def test_the_recreate_exports_the_store_value_over_the_operator_file(
    tmp_path: Path,
) -> None:
    out = _recreate(
        tmp_path,
        "SLACK_CHANNEL_ID=raw-file-value\n",
        {
            "ONEX_LANE_SETTING_NAMES": "SLACK_CHANNEL_ID",
            "ONEX_LANE_SETTING_SLACK_CHANNEL_ID": _CHANNEL,
        },
    )
    assert out == _CHANNEL


def test_the_recreate_without_store_settings_leaves_the_name_unset(
    tmp_path: Path,
) -> None:
    """Positive control for the test above: no store value, no export."""
    assert _recreate(tmp_path, "", {}) == ""


def test_the_host_reads_the_store_and_hands_it_to_the_recreate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> str:
        seen.append((list(argv), env))
        if argv[:2] == ["docker", "ps"]:
            return "container-1"
        if argv[:2] == ["docker", "inspect"]:
            return (
                '{"com.docker.compose.project.config_files": "/c/a.yml",'
                ' "com.docker.compose.project.working_dir": "/c"}'
            )
        return ""

    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(
        DockerStabilityIntegrationHost,
        "_lane_settings",
        lambda self: {"SLACK_CHANNEL_ID": _CHANNEL},
    )
    _host(tmp_path)._recreate_on("proj", (("svc", "sha256:new"),))
    _, env = next(c for c in seen if c[0][:2] == ["bash", "-c"])
    assert env is not None
    assert env["ONEX_LANE_SETTING_NAMES"] == "SLACK_CHANNEL_ID"
    assert env["ONEX_LANE_SETTING_SLACK_CHANNEL_ID"] == _CHANNEL


def test_the_host_refuses_before_any_docker_call_when_the_store_lacks_a_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: Sequence[str], **_: object) -> str:
        calls.append(list(argv))
        return ""

    def refuse(self: DockerStabilityIntegrationHost) -> dict[str, str]:
        raise RuntimeError("the store holds no SLACK_CHANNEL_ID")

    monkeypatch.setattr(module, "_run", fake_run)
    monkeypatch.setattr(DockerStabilityIntegrationHost, "_lane_settings", refuse)
    with pytest.raises(RuntimeError, match="SLACK_CHANNEL_ID"):
        _host(tmp_path)._recreate_on("proj", (("svc", "sha256:new"),))
    assert all(argv[0] != "bash" for argv in calls)

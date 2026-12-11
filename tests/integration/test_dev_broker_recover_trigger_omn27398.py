# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A local trigger file recovers the dev broker through a real docker subprocess (OMN-27398).

The unit tests inject the docker seam. This one leaves the handler's own ``subprocess`` path
untouched: a fake ``docker`` executable on ``PATH`` stands in for the daemon, the node
contract's real settings drive the idle tick, and the trigger and result files are real files
in a state directory. The failure class: a saturated dev broker could not be recovered because
the only path needed a working bus publish.
"""

from __future__ import annotations

import json
import stat
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as runtime,
)

pytestmark = pytest.mark.integration

NODE = (
    Path(__file__).resolve().parents[2]
    / "src/omnibase_infra/nodes/node_deploy_job_reading_effect"
)
SETTINGS: dict[str, Any] = yaml.safe_load((NODE / "contract.yaml").read_text())[
    "settings"
]

_FAKE_DOCKER = """#!/bin/sh
echo "$@" >> "$FAKE_DOCKER_LOG"
case "$1" in
  restart) echo "$2" ;;
  inspect) echo healthy ;;
esac
"""


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(_FAKE_DOCKER)
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "docker.log"
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setattr(
        runtime, "_agent", lambda: types.SimpleNamespace(STATE_DIR=state)
    )
    monkeypatch.setattr(runtime, "_idle_settings", lambda: SETTINGS)
    return state


def _write_trigger(state: Path, lane: str) -> None:
    (state / SETTINGS["broker_recover_trigger_file"]).write_text(
        json.dumps({"runtime_lane": lane, "requested_by": "integration"})
    )


def _record(state: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(
        (state / SETTINGS["broker_recover_result_file"]).read_text()
    )
    return record


def _docker_calls(state: Path) -> list[str]:
    log = state.parent / "docker.log"
    return log.read_text().splitlines() if log.exists() else []


def test_dev_trigger_restarts_the_broker_through_docker_and_records_recovered(
    fake_docker: Path,
) -> None:
    _write_trigger(fake_docker, "dev")

    runtime.check_broker_recover()

    container = SETTINGS["dev_broker_container"]
    calls = _docker_calls(fake_docker)
    assert calls[0] == f"restart {container}"
    assert calls[1].startswith("inspect ") and calls[1].endswith(container)
    assert not (fake_docker / SETTINGS["broker_recover_trigger_file"]).exists()
    assert _record(fake_docker)["outcome"] == "recovered"


def test_prod_trigger_is_refused_and_docker_is_never_run(fake_docker: Path) -> None:
    _write_trigger(fake_docker, "prod")

    runtime.check_broker_recover()

    assert _docker_calls(fake_docker) == []
    assert _record(fake_docker)["outcome"] == "refused"

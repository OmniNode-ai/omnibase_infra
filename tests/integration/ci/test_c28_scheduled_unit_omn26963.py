# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 schedule: the timer unit's own command grades a lane (OMN-26963).

Runs the exact ``ExecStart`` of ``onex-c28-consumer-flow.service`` the way
systemd hands it to bash, over a recorded lane observation: a healthy lane
exits 0 with a pass terminal event, a stalled subscription kind exits nonzero
with a fail terminal event, and a host with no lane set reads could_not_run.
"""

from __future__ import annotations

import configparser
import json
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[3]
_UNIT_DIR = _REPO / "deploy" / "c28-consumer-flow"
_SERVICE = _UNIT_DIR / "onex-c28-consumer-flow.service"
_TIMER = _UNIT_DIR / "onex-c28-consumer-flow.timer"
_RECORDED = (
    _REPO
    / "tests/unit/nodes/node_board_probe_effect/fixtures/consumer_flow_recorded.json"
)


def _read_unit(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(
        strict=False, interpolation=None, delimiters=("=",)
    )
    parser.optionxform = str
    parser.read_string(path.read_text(encoding="utf-8"))
    return parser


def _exec_start_argv() -> list[str]:
    commands = []
    pending = ""
    for raw_line in _SERVICE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\") and not line.endswith("\\\\"):
            pending += line[:-1] + " "
            continue
        line = pending + line
        pending = ""
        if line.startswith("ExecStart="):
            commands.append(line.removeprefix("ExecStart="))
    assert len(commands) == 1, commands
    command = commands[0].replace("$$", "$").replace("%%", "%").replace("\\\\", "\\")
    argv = shlex.split(command)
    assert argv[:2] == ["/bin/bash", "-c"] and len(argv) == 3, argv
    return argv


def _write_uv_shim(bin_dir: Path) -> None:
    """Stand in for ``uv`` so the unit's own command runs on the test interpreter.

    The unit calls ``uv run --frozen --no-sync python -m <module> ...``; a
    hosted runner has no synced checkout for uv to resolve, but the test's
    interpreter already carries the packages. The shim drops uv's own
    arguments and hands everything from ``python`` on to that interpreter, so
    the rest of ``ExecStart`` runs unchanged.
    """
    bin_dir.mkdir()
    shim = bin_dir / "uv"
    shim.write_text(
        "#!/bin/sh\n"
        "shift\n"
        'while [ "$1" != python ]; do shift; done\n'
        "shift\n"
        f'exec {shlex.quote(sys.executable)} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)


def _run_unit(tmp_path: Path, replay: Any, lane: bool) -> tuple[int, dict[str, Any]]:
    state = tmp_path / "state"
    shim_dir = tmp_path / "bin"
    _write_uv_shim(shim_dir)
    # A hosted runner keeps the packages' entry-point metadata on PYTHONPATH;
    # dropping it hides the node from `onex node`, so keep what is inherited.
    pythonpath = os.pathsep.join(
        [str(_REPO / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    )
    env = {
        "PATH": f"{shim_dir}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(Path.home()),
        "PYTHONPATH": pythonpath,
        "C28_INFRA_DIR": str(_REPO),
        "C28_STATE_ROOT": str(state),
        "C28_REPLAY_PATH": "",
        "C28_COMPOSE_PROJECT": "",
        "C28_BASE_URL": "",
    }
    if replay is not None:
        path = tmp_path / "observation.json"
        path.write_text(json.dumps(replay), encoding="utf-8")
        env["C28_REPLAY_PATH"] = str(path)
    if lane:
        env["C28_COMPOSE_PROJECT"] = "no-such-project"
        env["C28_BASE_URL"] = "http://127.0.0.1:9"
    done = subprocess.run(
        _exec_start_argv(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert (state / "workflow_result.json").exists(), done.stderr[-2000:]
    result = json.loads((state / "workflow_result.json").read_text(encoding="utf-8"))
    return done.returncode, result


def _recorded() -> dict[str, Any]:
    observed: dict[str, Any] = json.loads(_RECORDED.read_text(encoding="utf-8"))
    return observed


def test_timer_is_hourly_utc_and_targets_the_service() -> None:
    unit = _read_unit(_TIMER)
    assert unit["Timer"]["OnCalendar"] == "*-*-* *:03:00 UTC"
    assert unit["Timer"]["Persistent"] == "true"
    assert unit["Timer"]["Unit"] == "onex-c28-consumer-flow.service"
    assert unit["Install"]["WantedBy"] == "timers.target"
    assert _read_unit(_SERVICE)["Service"]["Type"] == "oneshot"


def test_known_good_lane_passes_the_scheduled_call(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, _recorded(), lane=False)
    assert code == 0
    assert result["terminal_payload"]["outcome"] == "pass"
    assert result["terminal_payload"]["success"] is True


def test_known_bad_lane_fails_the_scheduled_call(tmp_path: Path) -> None:
    observed = _recorded()
    for sample in observed["kinds"]["samples"]:
        sample[1].update(messages_out=0, flow_state="STALLED")
    code, result = _run_unit(tmp_path, observed, lane=False)
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "fail"
    assert result["terminal_payload"]["failures"]


def test_host_with_no_lane_reads_could_not_run(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, None, lane=False)
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"
    assert result["terminal_payload"]["success"] is False

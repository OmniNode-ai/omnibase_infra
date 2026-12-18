# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C11 and C12 schedules: timer units' own commands grade their respective receipts (OMN-26963).

Runs the exact ``ExecStart`` of each service unit the way systemd hands it to
bash, over recorded lane observations: a healthy lane exits 0 with a pass
terminal event, a bad lane exits nonzero with a fail terminal event, and a
host with no gateway or missing resources reads could_not_run.
"""

from __future__ import annotations

import configparser
import json
import os
import shlex
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class UnitSpec:
    """Constants for one scheduled unit pair (service + timer)."""

    name: str
    unit_dir: str
    service_file: str
    timer_file: str
    on_calendar: str
    env_prefix: str
    node_name: str
    fixtures_dir: str


_C11 = UnitSpec(
    name="c11-negative-paths",
    unit_dir="c11-negative-paths",
    service_file="onex-c11-negative-paths.service",
    timer_file="onex-c11-negative-paths.timer",
    on_calendar="*-*-* *:10:00 UTC",
    env_prefix="C11",
    node_name="node_c11_negative_paths_effect",
    fixtures_dir="omn19175",
)

_C12 = UnitSpec(
    name="c12-provider-catalogue",
    unit_dir="c12-provider-catalogue",
    service_file="onex-c12-provider-catalogue.service",
    timer_file="onex-c12-provider-catalogue.timer",
    on_calendar="*-*-* *:27:00 UTC",
    env_prefix="C12",
    node_name="node_c12_provider_catalogue_effect",
    fixtures_dir="omn19195",
)

_ALL_UNITS = [_C11, _C12]


def _service_path(spec: UnitSpec) -> Path:
    return _REPO / "deploy" / spec.unit_dir / spec.service_file


def _timer_path(spec: UnitSpec) -> Path:
    return _REPO / "deploy" / spec.unit_dir / spec.timer_file


def _fixtures_path(spec: UnitSpec) -> Path:
    return _REPO / "tests" / "fixtures" / spec.fixtures_dir


def _read_unit(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(
        strict=False, interpolation=None, delimiters=("=",)
    )
    parser.optionxform = str
    parser.read_string(path.read_text(encoding="utf-8"))
    return parser


def _exec_start_argv(service_path: Path) -> list[str]:
    commands = []
    pending = ""
    for raw_line in service_path.read_text(encoding="utf-8").splitlines():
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
    bin_dir.mkdir(parents=True, exist_ok=True)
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


def _run_unit(
    tmp_path: Path,
    spec: UnitSpec,
    replay: str | None,
) -> tuple[int, dict[str, Any]]:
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
        f"{spec.env_prefix}_INFRA_DIR": str(_REPO),
        f"{spec.env_prefix}_STATE_ROOT": str(state),
        f"{spec.env_prefix}_REPLAY_PATH": "",
        f"{spec.env_prefix}_BASE_URL": "",
    }
    if replay is not None:
        env[f"{spec.env_prefix}_REPLAY_PATH"] = str(_fixtures_path(spec) / replay)
    done = subprocess.run(
        _exec_start_argv(_service_path(spec)),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert (state / "workflow_result.json").exists(), done.stderr[-2000:]
    result = json.loads((state / "workflow_result.json").read_text(encoding="utf-8"))
    return done.returncode, result


# ---------------------------------------------------------------------------
# Timer / service structural checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", _ALL_UNITS, ids=[u.name for u in _ALL_UNITS])
def test_timer_cadence_and_service_type(spec: UnitSpec) -> None:
    timer = _read_unit(_timer_path(spec))
    assert timer["Timer"]["OnCalendar"] == spec.on_calendar
    assert timer["Timer"]["Persistent"] == "true"
    assert timer["Timer"]["Unit"] == spec.service_file
    assert timer["Install"]["WantedBy"] == "timers.target"
    service = _read_unit(_service_path(spec))
    assert service["Service"]["Type"] == "oneshot"


# ---------------------------------------------------------------------------
# C11 negative-paths lane tests
# ---------------------------------------------------------------------------


def test_c11_known_good_lane_passes(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, _C11, "lane_healthy.json")
    assert code == 0
    assert result["terminal_payload"]["outcome"] == "pass"
    assert result["terminal_payload"]["success"] is True


def test_c11_cross_tenant_leak_fails(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, _C11, "cross_tenant_leak.json")
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "fail"
    assert result["terminal_payload"]["success"] is False


def test_c11_no_gateway_reads_could_not_run(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, _C11, None)
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"
    assert result["terminal_payload"]["success"] is False


# ---------------------------------------------------------------------------
# C12 provider-catalogue lane tests
# ---------------------------------------------------------------------------


def test_c12_known_good_lane_passes(tmp_path: Path) -> None:
    code, result = _run_unit(tmp_path, _C12, "lane_healthy.json")
    assert code == 0
    assert result["terminal_payload"]["outcome"] == "pass"
    assert result["terminal_payload"]["success"] is True


def test_c12_nonexistent_replay_reads_could_not_run(tmp_path: Path) -> None:
    """A replay file that does not exist: the node cannot look and says so."""
    code, result = _run_unit(tmp_path, _C12, str(tmp_path / "does_not_exist.json"))
    assert code != 0
    assert result["terminal_payload"]["outcome"] == "could_not_run"
    assert result["terminal_payload"]["success"] is False

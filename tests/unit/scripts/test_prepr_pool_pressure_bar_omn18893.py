# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A proof host is judged by the pressure bars its caller passes (OMN-18893).

From 2026-12-23T16:55Z to 2026-12-24T13:05Z the landing prover started 39 jobs and 30
ended ``stopped:no_host``. The other work on the same hosts is admitted by CPU and IO
pressure, while this driver still refused any host over one runnable task per core, so
the hosts filled past the proof's bar and stayed there. The readings below are the
hosts' own at refused tries and during runs.
"""

from __future__ import annotations

import dataclasses
import subprocess
from typing import Any

import pytest

from omnibase_infra.models.prepr_pool import (
    ModelPreprPoolPressureBars,
    ModelPreprPoolProbe,
)
from tests.helpers.prepr_pool_overlay import pool_overlay_env
from tests.unit.scripts.test_prepr_runtime_pool_omn18893 import (
    CFG,
    NOW,
    FakeHost,
    FakeTransport,
    _params,
    pool,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("pool_overlay_env")]

BARS = {"bars": ModelPreprPoolPressureBars(cpu=60.0, io=40.0)}


class PressureHost(FakeHost):
    def __init__(self, cpu: str, io: str, **kw: Any) -> None:
        super().__init__(**kw)
        self.cpu, self.io = cpu, io


class PressureTransport(FakeTransport):
    """The probe also prints the two pressure lines, as the driver's probe does."""

    def run(self, host: Any, command: str, timeout: float) -> tuple[int, str]:
        rc, out = super().run(host, command, timeout)
        h = self.hosts.get(host.name)
        if "CORES=$(getconf" in command and isinstance(h, PressureHost):
            assert "/proc/pressure/cpu" in command and "/proc/pressure/io" in command
            out += f"CPUPSI={h.cpu}\nIOPSI={h.io}\n"
        return rc, out


def _verdict(host: FakeHost, **bars: Any) -> tuple[str, str]:
    cfg = dataclasses.replace(CFG, **bars)
    states = pool.survey(cfg, PressureTransport({"pool-a": host}), {}, NOW)
    state = next(s for s in states if s.host.name == "pool-a")
    return state.verdict, state.detail


def test_a_host_the_load_bar_refused_takes_a_proof_under_the_pressure_bars() -> None:
    # 2026-12-24T00:46Z, a five-change job: load 116.4 on 80 cores, CPU 39.5%, IO 2.0%
    host = PressureHost("39.53", "1.97", cores=80, load=116.4)
    assert _verdict(host)[0] == "OVERLOADED"
    assert _verdict(host, **BARS)[0] == "FREE"


def test_a_host_with_a_stalled_disk_is_refused_though_its_load_is_low() -> None:
    # 2026-12-24T08:37Z: taken at under one per core, its image build then ran out of time
    host = PressureHost("10.2", "62.0", cores=32, load=28.0)
    assert _verdict(host)[0] == "FREE"
    verdict, detail = _verdict(host, **BARS)
    assert verdict == "OVERLOADED"
    assert "IO pressure 62.0% > 40%" in detail and "CPU" not in detail


def test_a_host_over_the_cpu_bar_is_refused_by_name() -> None:
    verdict, detail = _verdict(
        PressureHost("86.45", "14.45", cores=80, load=139.0), **BARS
    )
    assert verdict == "OVERLOADED" and "CPU pressure 86.5% > 60%" in detail


@pytest.mark.parametrize(("cpu", "io"), [("", ""), ("5.0", ""), ("", "5.0")])
def test_an_unread_pressure_leaves_the_load_bar_to_decide(cpu: str, io: str) -> None:
    verdict, detail = _verdict(PressureHost(cpu, io, cores=80, load=116.4), **BARS)
    assert verdict == "OVERLOADED" and "ratio 1.46 > 1.0" in detail
    assert _verdict(PressureHost(cpu, io, cores=80, load=40.0), **BARS)[0] == "FREE"


def test_a_lease_still_makes_a_host_busy_whatever_its_pressure() -> None:
    host = PressureHost("1.0", "1.0", slot=2)
    assert _verdict(host, **BARS)[0] == "BUSY"


def test_the_probe_reads_the_some_avg60_of_a_pressure_file(tmp_path: Any) -> None:
    for name, line in (("cpu", "47.03"), ("io", "12.08")):
        (tmp_path / name).write_text(
            f"some avg10=39.61 avg60={line} avg300=36.01 total=3778865172\n"
            "full avg10=0.00 avg60=99.00 avg300=0.00 total=0\n"
        )
    command = ModelPreprPoolProbe.command([8085], "p", "lease")
    parts = [p for p in command.split("; ") if p.startswith(("echo CPU", "echo IOP"))]
    shell = "; ".join(parts).replace("/proc/pressure", str(tmp_path))
    out = subprocess.run(
        ["sh", "-c", shell], capture_output=True, text=True, check=True
    ).stdout
    probe = ModelPreprPoolProbe.parse(0, "CORES=4\nLOAD=1.0\n" + out)
    assert (probe.cpu_pressure, probe.io_pressure) == (47.03, 12.08)
    # a host with no such file prints nothing after the equals sign: unread, never zero
    bare = ModelPreprPoolProbe.parse(0, "CORES=4\nLOAD=1.0\nCPUPSI=\nIOPSI=\n")
    assert bare.cpu_pressure is None and bare.io_pressure is None


def test_a_run_on_a_named_host_is_judged_by_the_same_bars(tmp_path: Any) -> None:
    hosts = {"pool-a": PressureHost("39.53", "1.97", cores=80, load=116.4)}
    refused, why = pool.run_proof(
        CFG, PressureTransport(hosts), _params(tmp_path), "lane-x", 75, "pool-a", []
    )
    assert refused == pool.EXIT_NO_FREE_HOST and "OVERLOADED" in why
    code, _text = pool.run_proof(
        dataclasses.replace(CFG, **BARS),
        PressureTransport(hosts),
        _params(tmp_path),
        "lane-x",
        75,
        "pool-a",
        [],
    )
    assert code != pool.EXIT_NO_FREE_HOST


def test_one_bar_without_the_other_is_refused(capsys: Any) -> None:
    assert pool.main(["--max-cpu-pressure", "60", "status"]) == pool.EXIT_USAGE
    assert "go together" in capsys.readouterr().err

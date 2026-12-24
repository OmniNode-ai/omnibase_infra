# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-18893: the pool's ``status`` command, its real probe run by a real shell on this machine, judged by the bars given."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.prepr_pool_overlay import pool_overlay_env
from tests.scripts.ledger_reader_stub import LedgerReaderStub

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("pool_overlay_env")]

POOL_PY = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "runtime_build"
    / "prepr_runtime_pool.py"
)
TABLE = """\
schema_version: 1
slot:
  compose_project: omn18893-no-such-project
  ports: [1]
  lease_dir: .omn18893-no-such-lease
  work_root_prefix: omn18893-
  model_endpoint: "http://192.0.2.10:8000/v1/chat/completions"
  max_load_ratio: {ratio}
hosts:
  - name: this-machine
    ssh_target: "192.0.2.11"
    surface: this-runtime
    os: linux
    status: pool
"""


class LocalShell:
    """The driver's transport, without ssh: the probe text runs in this machine's shell."""

    def run(self, _host: Any, command: str, timeout: float) -> tuple[int, str]:
        done = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return done.returncode, done.stdout

    def put(self, _host: Any, _local: Path, _remote: str) -> int:
        raise AssertionError("status copies nothing")


@pytest.fixture
def pool() -> Any:
    spec = importlib.util.spec_from_file_location("prepr_runtime_pool_cli", POOL_PY)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_status_judges_this_machine_by_the_bars_it_is_given(
    pool: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name, value in LedgerReaderStub(tmp_path / "ledger").env().items():
        monkeypatch.setenv(name, value)

    def status(ratio: float, *bars: str) -> dict[str, Any]:
        table = tmp_path / "pool.yaml"
        table.write_text(TABLE.format(ratio=ratio), encoding="utf-8")
        argv = ["--config", str(table), *bars, "status", "--json"]
        assert pool.main(argv, transport=LocalShell()) == pool.EXIT_PASS
        (row,) = json.loads(capsys.readouterr().out)
        assert row["cores"] > 0
        return dict(row)

    # a load bar nothing passes: with no pressure bar given it refuses this machine
    refused = status(-1.0)
    assert refused["verdict"] == "OVERLOADED" and "ratio" in refused["detail"]

    wide = status(-1.0, "--max-cpu-pressure", "100", "--max-io-pressure", "100")
    if Path("/proc/pressure/cpu").exists() and wide["cpu_pressure"] is not None:
        assert 0.0 <= wide["cpu_pressure"] <= 100.0
        assert 0.0 <= wide["io_pressure"] <= 100.0
        assert wide["verdict"] == "FREE", wide
        shut = status(1e9, "--max-cpu-pressure", "-1", "--max-io-pressure", "-1")
        assert shut["verdict"] == "OVERLOADED"
        assert "CPU pressure" in shut["detail"] and "IO pressure" in shut["detail"]
    else:  # a machine that reports no pressure keeps the load bar
        assert wide["cpu_pressure"] is None
        assert wide["verdict"] == "OVERLOADED" and "ratio" in wide["detail"]

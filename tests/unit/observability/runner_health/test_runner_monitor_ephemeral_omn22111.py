# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Supervisor test (OMN-22111): a finished ephemeral runner container is replaced.

An ``--ephemeral`` runner exits 0 after its one job. ``runner-monitor.sh`` is the
declared supervisor: it recreates that container from the image through the same
verified, capped, token-minting ``auto_bounce`` path, and does not page for it.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from tests.unit.observability.runner_health.test_runner_monitor_bounce_safety import (
    PREFIX,
    Scenario,
    _run_monitor,
)

pytestmark = pytest.mark.unit


def _label_shim(tmp_path: Path, ephemeral: set[str]) -> str:
    """A docker front that answers the ephemeral label query, else defers to the base mock."""
    shim = tmp_path / "shim"
    shim.mkdir()
    marked = " ".join(sorted(ephemeral))
    body = (
        "#!/usr/bin/env bash\n"
        f'BASE="{tmp_path}/bin/docker"\n'
        'if [[ "${1:-}" == inspect && "$*" == *onex.runner.ephemeral* ]]; then\n'
        '  name="${@: -1}"\n'
        f'  for m in {marked}; do [[ "$m" == "$name" ]] && {{ echo true; exit 0; }}; done\n'
        '  echo ""; exit 0\n'
        "fi\n"
        'exec "$BASE" "$@"\n'
    )
    f = shim / "docker"
    f.write_text(body, encoding="utf-8")
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return f"{shim}:{tmp_path}/bin:{os.environ.get('PATH', '')}"


def _exited(
    scen: Scenario, idx: int, status: str = "Exited (0) 12 seconds ago"
) -> None:
    lines = [
        f"{PREFIX}-{i}\t{status if i == idx else 'Up 3 hours (healthy)'}"
        for i in range(1, scen.fleet_count + 1)
    ]
    (scen.root / "ps.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (scen.root / "status" / f"{PREFIX}-{idx}").write_text("exited", encoding="utf-8")


def test_finished_ephemeral_container_is_replaced(tmp_path: Path) -> None:
    scen = Scenario(tmp_path / "scen", fleet_count=4)
    _exited(scen, 2)
    path = _label_shim(tmp_path, {f"{PREFIX}-2"})
    state, output = _run_monitor(tmp_path, scen, extra_env={"PATH": path})
    assert scen.all_recreated() == [f"{PREFIX}-2"], output
    assert state["alert_count"] == 0, "routine ephemeral turnover must not page"


def test_exited_non_ephemeral_container_is_not_auto_replaced(tmp_path: Path) -> None:
    """Control: the label gates the behaviour; a plain exited runner keeps today's handling."""
    scen = Scenario(tmp_path / "scen", fleet_count=4)
    _exited(scen, 2)
    path = _label_shim(tmp_path, set())
    _state, output = _run_monitor(tmp_path, scen, extra_env={"PATH": path})
    assert scen.all_recreated() == [], output


def test_ephemeral_container_that_failed_is_not_silently_replaced(
    tmp_path: Path,
) -> None:
    """A non-zero exit is a failure to surface, not routine turnover."""
    scen = Scenario(tmp_path / "scen", fleet_count=4)
    _exited(scen, 2, status="Exited (1) 12 seconds ago")
    path = _label_shim(tmp_path, {f"{PREFIX}-2"})
    _state, output = _run_monitor(tmp_path, scen, extra_env={"PATH": path})
    assert scen.all_recreated() == [], output


def _cache_shim(tmp_path: Path, running: bool) -> str:
    """Front docker: answer the running-ephemeral probe, defer everything else."""
    shim = tmp_path / "shim2"
    shim.mkdir()
    f = shim / "docker"
    f.write_text(
        "#!/usr/bin/env bash\n"
        f'BASE="{tmp_path}/bin/docker"\n'
        'if [[ "${1:-}" == ps && "$*" == *status=running* && "$*" == *onex.runner.ephemeral=true* ]]; then\n'
        f"  {'echo abc123' if running else 'true'}; exit 0\n"
        "fi\n"
        'exec "$BASE" "$@"\n',
        encoding="utf-8",
    )
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return f"{shim}:{tmp_path}/bin:{os.environ.get('PATH', '')}"


def _fill(root: Path, sizes_kb: dict[str, int]) -> None:
    for name, kb in sizes_kb.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "blob").write_bytes(b"x" * 1024 * kb)


def _tree_kb(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) // 1024


def test_cache_over_cap_is_trimmed_when_no_ephemeral_job_is_running(
    tmp_path: Path,
) -> None:
    scen = Scenario(tmp_path / "scen", fleet_count=2)
    cache = tmp_path / "cache"
    _fill(cache, {"pip": 3000, "pre-commit": 500, "npm": 200})
    env = {
        "PATH": _cache_shim(tmp_path, running=False),
        "RUNNER_EPHEMERAL_CACHE_ROOT": str(cache),
        "RUNNER_EPHEMERAL_CACHE_CAP_KB": "2000",
    }
    _run_monitor(tmp_path, scen, extra_env=env)
    assert _tree_kb(cache) <= 2000, "cache stayed over its cap"
    assert (cache / "pre-commit" / "blob").exists(), "only the largest cache is cleared"
    assert (cache / "pip").is_dir(), "the mount point itself must survive"


def test_cache_is_left_alone_while_an_ephemeral_job_runs(tmp_path: Path) -> None:
    scen = Scenario(tmp_path / "scen", fleet_count=2)
    cache = tmp_path / "cache"
    _fill(cache, {"pip": 3000})
    env = {
        "PATH": _cache_shim(tmp_path, running=True),
        "RUNNER_EPHEMERAL_CACHE_ROOT": str(cache),
        "RUNNER_EPHEMERAL_CACHE_CAP_KB": "2000",
    }
    _run_monitor(tmp_path, scen, extra_env=env)
    assert _tree_kb(cache) >= 3000, "a cache under a running job must not be cleared"


def test_cache_under_cap_is_untouched(tmp_path: Path) -> None:
    scen = Scenario(tmp_path / "scen", fleet_count=2)
    cache = tmp_path / "cache"
    _fill(cache, {"pip": 500})
    env = {
        "PATH": _cache_shim(tmp_path, running=False),
        "RUNNER_EPHEMERAL_CACHE_ROOT": str(cache),
        "RUNNER_EPHEMERAL_CACHE_CAP_KB": "2000",
    }
    _run_monitor(tmp_path, scen, extra_env=env)
    assert _tree_kb(cache) >= 500

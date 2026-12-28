# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool run removes the work directories that earlier runs left on its member (OMN-27689).

The teardown phase removes a run's own work directory. When that phase does not
finish, the directory stays, and no later run reuses another holder's key. The
clone phase removes such a directory once nothing in it has changed for longer
than any run lasts. The real script runs here; with no ``CLONE_BASE_URL`` it
stops right after the clean-up, before any clone or docker call.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
PROVE = ROOT / "scripts/runtime_build/prepr_pool_prove.sh"
DRIVER = ROOT / "scripts/runtime_build/prepr_runtime_pool.py"

_OLD_S = 8 * 3600


def _work(home: Path, name: str, *, age_s: int) -> Path:
    work = home / name
    (work / "root").mkdir(parents=True)
    (work / "build.log").write_text("log\n", encoding="utf-8")
    stamp = time.time() - age_s
    for path in (work / "build.log", work / "root", work):
        os.utime(path, (stamp, stamp))
    return work


def _source_tree(home: Path, work: Path) -> Path:
    key = re.sub(r"[^A-Za-z0-9._-]", "_", f"{work.resolve()}/root/omnibase_infra")
    tree = home / ".omnibase/state/deploy_source_trees" / key
    tree.mkdir(parents=True)
    return tree


def _clone_phase(home: Path, **extra: str) -> str:
    params = home / "params.env"
    values = {"TAG": "t", "W": str(home / "prove-pool-now-hosta"), **extra}
    params.write_text(
        "".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8"
    )
    env = {k: v for k, v in os.environ.items() if k != "CLONE_BASE_URL"}
    env["HOME"] = str(home)
    proc = subprocess.run(
        ["bash", str(PROVE), str(params), "clone"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert "CLONE_BASE_URL" in proc.stderr, proc.stderr
    return proc.stdout


def test_a_dead_runs_work_directory_and_source_trees_are_removed(
    tmp_path: Path,
) -> None:
    home = tmp_path.resolve()
    dead = _work(home, "prove-pool-earlier-hosta", age_s=_OLD_S)
    tree = _source_tree(home, dead)

    out = _clone_phase(home, WORK_PREFIX="prove-pool-", MEMBER="hosta")

    assert not dead.exists()
    assert not tree.exists()
    assert "swept dead work directory prove-pool-earlier-hosta" in out


def test_recent_other_member_linked_and_unrelated_directories_stay(
    tmp_path: Path,
) -> None:
    home = tmp_path.resolve()
    recent = _work(home, "prove-pool-recent-hosta", age_s=60)
    other_member = _work(home, "prove-pool-earlier-hostb", age_s=_OLD_S)
    unrelated = _work(home, "keep-me-hosta", age_s=_OLD_S)
    moved = _work(home, "moved", age_s=_OLD_S)
    link = home / "prove-pool-moved-hosta"
    link.symlink_to(moved)

    _clone_phase(home, WORK_PREFIX="prove-pool-", MEMBER="hosta")

    assert recent.is_dir()
    assert other_member.is_dir()
    assert unrelated.is_dir()
    assert link.is_symlink()
    assert (moved / "build.log").is_file()


def test_a_run_that_names_no_member_removes_no_other_directory(
    tmp_path: Path,
) -> None:
    home = tmp_path.resolve()
    dead = _work(home, "prove-pool-earlier-hosta", age_s=_OLD_S)

    _clone_phase(home)

    assert dead.is_dir()


def test_the_driver_names_the_prefix_and_the_member() -> None:
    text = DRIVER.read_text(encoding="utf-8")
    assert 'f"WORK_PREFIX={shlex.quote(cfg.work_root_prefix)}"' in text
    assert 'f"MEMBER={shlex.quote(host.name)}"' in text

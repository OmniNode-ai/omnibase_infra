# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: the h202 pools install by hardlink, and one job cannot change the packages a later job gets.

Measured 2026-12-23 on h202: uv copied its packages out of a cache on another mount, ext4 flushed each copied file when
it was closed (about 26 ms each), one 670 MB environment took 10 to 26 minutes, and installs that long ended exit 141.
Each runner now keeps its uv cache on its own work mount, so uv hardlinks. A hardlinked file IS the cache file, so the
job-completed hook checks the cache against each wheel's RECORD before the next job reads it.
"""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, read_runner_compose

pytestmark = pytest.mark.unit

DOCKER = Path(__file__).resolve().parents[2] / "docker"


def _pools() -> dict[str, int]:
    """The job pools of the host row that carries the h202 merge-queue pool, read from the fleet config."""
    config = load_runner_fleet_config(DOCKER.parent / "config" / "runner_fleet.yaml")
    (row,) = [
        host
        for host in config.hosts
        if any(p.runner_name_prefix == "h202-ci-mq-runner" for p in host.pools)
    ]
    return {
        p.runner_name_prefix: p.expected_count
        for p in row.pools
        if {"action", "merge-queue"} & set(p.classes)
    }


POOLS = _pools()
WORK = f"{RUNNER_HOME}/actions-runner/_work"


def _compose(prefix: str) -> Path:
    return DOCKER / f"docker-compose.runners-{prefix}.yml"


def _document(prefix: str) -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load(read_runner_compose(_compose(prefix))))


def test_the_host_has_its_general_and_merge_queue_pools() -> None:
    assert sorted(POOLS.values()) == [4, 16]


@pytest.mark.parametrize("prefix", POOLS)
def test_uv_hardlinks_out_of_a_cache_on_the_runners_own_work_mount(prefix: str) -> None:
    services = _document(prefix)["services"]
    assert len(services) == POOLS[prefix]
    for name, service in services.items():
        env = service["environment"]
        assert env["UV_LINK_MODE"] == "hardlink", name
        assert env["UV_CACHE_DIR"] == f"{WORK}/.uv-cache", name
        targets = [
            str(v).split(":")[1] for v in service["volumes"] if isinstance(v, str)
        ]
        # A mount at or under the cache path would put the cache on another mount and uv would copy again.
        assert not [t for t in targets if t.startswith(f"{WORK}/")], name
        assert f"{RUNNER_HOME}/.cache/uv" not in targets, name


@pytest.mark.parametrize("prefix", POOLS)
def test_no_runner_of_the_pool_mounts_another_runners_cache(prefix: str) -> None:
    services = _document(prefix)["services"]
    sources = [
        str(v).split(":")[0]
        for service in services.values()
        for v in service["volumes"]
        if isinstance(v, str) and str(v).split(":")[1] == WORK
    ]
    assert len(sources) == len(set(sources)) == POOLS[prefix]


def _gnu_tools() -> bool:
    for argv in (["realpath", "-m", "."], ["df", "--output=pcent", "."]):
        try:
            done = subprocess.run(argv, capture_output=True, timeout=10, check=False)
        except OSError:
            return False
        if done.returncode != 0:
            return False
    return True


needs_gnu = pytest.mark.skipif(
    not _gnu_tools(),
    reason="the hook needs GNU realpath and df (the runner image and Linux CI have them)",
)


def _record_line(rel: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{rel},sha256={digest.decode()},{len(data)}\n"


def _wheel(work: Path, name: str, data: bytes = b"VALUE = 1\n") -> Path:
    """One unpacked wheel in the cache, as uv lays it out: the files and a RECORD of their hashes."""
    entry = work / ".uv-cache" / "archive-v0" / name
    (entry / name).mkdir(parents=True)
    (entry / f"{name}-1.0.dist-info").mkdir()
    (entry / name / "__init__.py").write_bytes(data)
    record = f"{name}-1.0.dist-info/RECORD"
    (entry / record).write_text(
        _record_line(f"{name}/__init__.py", data) + f"{record},,\n", encoding="utf-8"
    )
    return entry


@pytest.fixture(params=POOLS)
def hook(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    content = yaml.safe_load(_compose(request.param).read_text(encoding="utf-8"))[
        "configs"
    ]["runner-job-completed"]["content"]
    path = tmp_path / "runner-job-completed.sh"
    path.write_text(str(content).replace("$$", "$"), encoding="utf-8")
    return path


def _run(hook: Path, home: Path, drop_percent: str = "101") -> str:
    env = dict(os.environ)
    # OMN-28167: the CI runner that runs this test declares its own job temp folder; the hook under test must not see it.
    env.pop("RUNNER_JOB_TMP_DIR", None)
    env["RUNNER_HOME"] = str(home)
    env["RUNNER_UV_CACHE_DROP_PERCENT"] = drop_percent
    done = subprocess.run(
        ["bash", "-e", "-o", "pipefail", str(hook)],  # the flags the runner uses
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout + done.stderr


@needs_gnu
def test_a_job_that_edits_an_installed_file_loses_the_cache_entry(
    hook: Path, tmp_path: Path
) -> None:
    home = tmp_path / "actions-runner"
    work = home / "_work"
    edited, kept = _wheel(work, "edited"), _wheel(work, "kept")
    _run(hook, home)
    venv = work / "repo" / ".venv"
    venv.mkdir(parents=True)
    os.link(edited / "edited" / "__init__.py", venv / "edited.py")
    os.link(kept / "kept" / "__init__.py", venv / "kept.py")

    # An in-place write of the same size: it goes through the hardlink into the cache.
    with (venv / "edited.py").open("r+b") as handle:
        handle.write(b"VALUE = 2\n")

    output = _run(hook, home)

    assert not edited.exists(), output
    assert (kept / "kept" / "__init__.py").read_bytes() == b"VALUE = 1\n"
    assert not (work / "repo").exists()


@needs_gnu
@pytest.mark.parametrize("change", ["longer", "added", "removed"])
def test_a_changed_added_or_removed_file_drops_the_entry(
    hook: Path, tmp_path: Path, change: str
) -> None:
    home = tmp_path / "actions-runner"
    entry = _wheel(home / "_work", "pkg")
    _run(hook, home)
    module = entry / "pkg" / "__init__.py"
    if change == "longer":
        module.write_bytes(b"VALUE = 100\n")
        os.utime(module, (0, 0))  # an old time does not hide a size change
    elif change == "added":
        (entry / "pkg" / "extra.py").write_bytes(b"")
    else:
        module.unlink()

    output = _run(hook, home)

    assert not entry.exists(), output


@needs_gnu
def test_an_unchanged_cache_is_kept_from_job_to_job(hook: Path, tmp_path: Path) -> None:
    home = tmp_path / "actions-runner"
    entry = _wheel(home / "_work", "pkg")

    _run(hook, home)
    _run(hook, home)

    assert (entry / "pkg" / "__init__.py").is_file()


@needs_gnu
def test_a_full_volume_drops_this_runners_cache(hook: Path, tmp_path: Path) -> None:
    home = tmp_path / "actions-runner"
    _wheel(home / "_work", "pkg")

    _run(hook, home, drop_percent="0")

    assert not (home / "_work" / ".uv-cache").exists()

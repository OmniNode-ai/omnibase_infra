# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: runner job folders, and the h053 general pool's tool caches, are declared volumes with a size limit each.

Read 2026-12-29 on h053: the container engine's layer store is on the system drive, each general runner had written
up to 10.8 GB into its own layer (9.2 GB of it under the tool cache directory), and the merge-queue runners bound their
work folders (4.4 to 11 GB each) from the system drive. The job and tool cache volumes use each runner's own folders on the
first fast drive. The engine keeps its image store on a separate drive. The h051 pool has job folder volumes only: its
tool caches stay in the container layers, because sixteen tool cache volumes do not fit under its fast drive's mark.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter
from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, read_runner_compose

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"
DOCKERFILE = DOCKER / "runners" / "Dockerfile"
SUDOERS_GRANT = "runner ALL=(root) NOPASSWD: "
WORK = f"{RUNNER_HOME}/actions-runner/_work"
SECOND_DRIVE = "/mnt/h053-nvme2"
FIRST_DRIVE = "/mnt/h053-nvme"
LIMIT_LABEL = "ai.omninode.size-limit-mb"
TMPDIR_NAME = "tmp"  # the runner's TMPDIR, a directory of its home
WORK_LIMIT = "RUNNER_WORK_VOLUME_MAX_MB"
TOOL_LIMIT = "RUNNER_TOOL_CACHE_VOLUME_MAX_MB"
H051_POOL = "hp051-omnibase-ci-runner"
H051_FAST_DRIVE = "/mnt/h051-nvme"
POOLS = {"hp053-ci-runner": 12, "hp053-ci-mq-runner": 4, H051_POOL: 16}
# The pools whose tool cache is a volume of its own. The h053 merge-queue pool keeps its tools inside the work volume.
TOOL_CACHE_VOLUME_POOLS = {"hp053-ci-runner"}
# Read 2026-12-30 on the 12 h053 runners, MiB: the largest tool cache without its terraform copies, and the most a job
# folder holds when the hook runs (kept state and the job's temp folder). A limit under these trims every job.
MEASURED_TOOL_CACHE_MB, MEASURED_WORK_FOLDER_MB = 4942, 2400
# Twelve h053 runners at both limits, MiB: the total this pool was lowered to.
H053_DECLARED_TOTAL_MB = 90 * 1024


def _document(prefix: str) -> dict[str, Any]:
    path = DOCKER / f"docker-compose.runners-{prefix}.yml"
    return cast("dict[str, Any]", yaml.safe_load(read_runner_compose(path)))


def _mounts(service: dict[str, Any]) -> dict[str, str]:
    """Read both mount forms so a nested bind cannot hide the tool cache."""
    out: dict[str, str] = {}
    for volume in service["volumes"]:
        if isinstance(volume, str):
            source, _, target = (
                volume.removesuffix(":ro").removesuffix(":rw").rpartition(":")
            )
        else:
            source, target = volume.get("source", ""), volume["target"]
        assert target not in out, (target, source)
        out[target] = source
    return out


def _covering_source(mounts: dict[str, str], path: str) -> str | None:
    found = [t for t in mounts if path == t or path.startswith(f"{t}/")]
    return mounts[max(found, key=len)] if found else None


def test_the_engine_data_root_of_the_host_is_the_second_fast_drive() -> None:
    host = next(h for h in load_runner_fleet_config(FLEET).hosts if h.host == "h053")
    image_store = [
        v.mount for v in host.volumes if EnumHostVolumeWriter.IMAGE_STORE in v.writers
    ]
    assert image_store == [SECOND_DRIVE]


@pytest.mark.parametrize("prefix", POOLS)
def test_job_folder_and_tool_cache_are_own_volumes_with_a_limit(prefix: str) -> None:
    document = _document(prefix)
    services, declared = document["services"], document["volumes"]
    assert len(services) == POOLS[prefix]
    seen: list[str] = []
    for name, service in services.items():
        env, mounts = service["environment"], _mounts(service)
        tools = env.get("AGENT_TOOLSDIRECTORY", f"{WORK}/_tool")
        checked = [(WORK, WORK_LIMIT)]
        if tools.startswith(WORK):
            checked.append((tools, WORK_LIMIT))
        elif prefix in TOOL_CACHE_VOLUME_POOLS:
            checked.append((tools, TOOL_LIMIT))
        else:  # the tool cache stays in the container layer
            assert _covering_source(mounts, tools) is None, name
            assert TOOL_LIMIT not in env, name
        for path, limit_var in checked:
            source = _covering_source(mounts, path)
            assert source in declared, (name, path, source)
            assert declared[source]["name"] == source, (name, source)
            limit = declared[source]["labels"][LIMIT_LABEL]
            assert int(limit) > 0, (name, source)
            assert env[limit_var] == limit, (name, source, limit_var)
            seen.append(source)
    distinct = set(seen)
    per_runner = 2 if prefix in TOOL_CACHE_VOLUME_POOLS else 1
    assert len(distinct) == per_runner * POOLS[prefix], sorted(distinct)


@pytest.mark.parametrize("prefix", POOLS)
def test_no_job_folder_or_cache_is_bound_from_the_system_drive(prefix: str) -> None:
    for name, service in _document(prefix)["services"].items():
        for target, source in _mounts(service).items():
            if "/.cache/" in target or target.endswith(
                (f"/{TMPDIR_NAME}", "/.npm", "/_work")
            ):
                if source.startswith("/"):
                    drive = H051_FAST_DRIVE if prefix == H051_POOL else FIRST_DRIVE
                    assert source.startswith(f"{drive}/"), (name, target, source)


def test_fleet_allows_runner_work_and_cache_only_on_the_first_fast_drive() -> None:
    host = next(h for h in load_runner_fleet_config(FLEET).hosts if h.host == "h053")
    assert host.job_dir_host_root == f"{FIRST_DRIVE}/runners/hp053-ci-runner"
    assert host.declared_count("action") == POOLS["hp053-ci-runner"]
    assert host.declared_count("merge-queue") == 0
    for writer in (EnumHostVolumeWriter.RUNNER_WORK, EnumHostVolumeWriter.RUNNER_CACHE):
        mounts = [v.mount for v in host.volumes if writer in v.writers]
        assert mounts == [FIRST_DRIVE], (writer, mounts)

    # Drive reading on 2026-12-30 at 1:33 PM Eastern. Charge both limits in
    # full, even if the existing work folders give back no space.
    capacity_bytes, used_bytes = 943_940_464_640, 705_800_355_840
    services = _document(host.runner_name_prefix)["services"]
    assert len(services) == host.declared_count("action")
    pool_mib = sum(
        int(service["environment"][limit])
        for service in services.values()
        for limit in (WORK_LIMIT, TOOL_LIMIT)
    )
    assert 100 * (used_bytes + pool_mib * 1024**2) < 85 * capacity_bytes


def _assert_backing_folders(prefix: str, drive: str) -> None:
    document = _document(prefix)
    targets = {WORK: "work"}
    if prefix in TOOL_CACHE_VOLUME_POOLS:
        targets["/opt/hostedtoolcache"] = "toolcache"
    for number in range(1, POOLS[prefix] + 1):
        name = f"{prefix}-{number}"
        service = document["services"][name]
        mounts = _mounts(service)
        for target, folder in targets.items():
            source = mounts[target]
            assert source == f"{name}-{folder}", (name, target)
            volume = document["volumes"][source]
            assert volume.get("driver", "local") == "local", source
            assert volume.get("driver_opts") == {
                "type": "none",
                "o": "bind",
                "device": f"{drive}/runners/{prefix}/{number}/{folder}",
            }, (name, target)
        tools = service["environment"].get("AGENT_TOOLSDIRECTORY", f"{WORK}/_tool")
        if prefix in TOOL_CACHE_VOLUME_POOLS:
            assert _covering_source(mounts, tools) == f"{name}-toolcache", name
        elif tools.startswith(WORK):
            assert _covering_source(mounts, tools) == f"{name}-work", name
        else:
            assert _covering_source(mounts, tools) is None, name


def test_every_h051_volume_is_backed_by_the_runners_own_folder_on_the_fast_drive() -> (
    None
):
    host = next(h for h in load_runner_fleet_config(FLEET).hosts if h.host == "h051")
    fast = next(v for v in host.volumes if v.mount == H051_FAST_DRIVE)
    assert EnumHostVolumeWriter.RUNNER_WORK in fast.writers
    _assert_backing_folders(H051_POOL, H051_FAST_DRIVE)


@pytest.mark.parametrize("prefix", ["hp053-ci-runner", "hp053-ci-mq-runner"])
def test_runner_volumes_on_first_drive(prefix: str) -> None:
    _assert_backing_folders(prefix, FIRST_DRIVE)


@pytest.mark.parametrize("prefix", ["hp053-ci-runner", H051_POOL])
def test_the_limits_hold_what_a_runner_keeps_and_the_h053_total_stays_lowered(
    prefix: str,
) -> None:
    environments = [s["environment"] for s in _document(prefix)["services"].values()]
    limits = {(int(e[WORK_LIMIT]), int(e.get(TOOL_LIMIT, 0))) for e in environments}
    assert len(limits) == 1, limits
    work, tools = limits.pop()
    assert work >= MEASURED_WORK_FOLDER_MB
    if prefix in TOOL_CACHE_VOLUME_POOLS:
        assert tools >= MEASURED_TOOL_CACHE_MB
    else:
        assert not tools
    assert POOLS["hp053-ci-runner"] * (work + tools) <= H053_DECLARED_TOTAL_MB


def _hook(prefix: str, tmp_path: Path) -> Path:
    content = _document(prefix)["configs"]["runner-job-completed"]["content"]
    path = tmp_path / "runner-job-completed.sh"
    path.write_text(content.replace("$$", "$"), encoding="utf-8")
    return path


def _aged(folder: Path, mib: int, age_days: int) -> Path:
    folder.mkdir(parents=True)
    (folder / "blob").write_bytes(os.urandom(mib * 1024 * 1024))
    stamp = time.time() - age_days * 86400
    os.utime(folder, (stamp, stamp))
    return folder


def _run(hook: Path, home: Path, **extra: str) -> None:
    env = {"PATH": os.environ["PATH"], "RUNNER_HOME": str(home), **extra}
    env["RUNNER_TERRAFORM_PLUGIN_CACHE_DIR"] = str(home / "no-shared-cache")
    result = subprocess.run(
        ["bash", "-e", str(hook)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("prefix", POOLS)
def test_a_tool_cache_over_its_limit_loses_the_oldest_version_first(
    prefix: str, tmp_path: Path
) -> None:
    home, tools = tmp_path / "actions-runner", tmp_path / "toolcache"
    (home / "_work").mkdir(parents=True)
    old = _aged(tools / "Python" / "3.11.0", mib=3, age_days=30)
    new = _aged(tools / "Python" / "3.12.0", mib=3, age_days=1)
    outside = _aged(tmp_path / "shared" / "kept", mib=3, age_days=90)
    (tools / "terraform-plugin-cache").symlink_to(outside.parent)

    _run(
        _hook(prefix, tmp_path),
        home,
        RUNNER_TOOL_CACHE=str(tools),
        **{TOOL_LIMIT: "4"},
    )

    assert not old.exists()
    assert new.is_dir()
    assert outside.is_dir()


@pytest.mark.parametrize("prefix", POOLS)
def test_a_work_folder_over_its_limit_drops_kept_state_but_not_the_temp_folder(
    prefix: str, tmp_path: Path
) -> None:
    home = tmp_path / "actions-runner"
    temp = _aged(home / "_work" / "_temp", mib=1, age_days=60)
    store = _aged(home / "_work" / ".pnpm-store", mib=6, age_days=30)

    _run(_hook(prefix, tmp_path), home, **{WORK_LIMIT: "4"})

    assert not store.exists()
    assert temp.is_dir()


def _sudo_stand_in(tmp_path: Path) -> tuple[str, Path]:
    """A ``sudo`` that unlocks and removes every path it is given, as root would, and records how it was called.

    Returns the ``PATH`` that finds it and the file of its calls.
    """
    shim = tmp_path / "bin"
    shim.mkdir()
    calls = shim / "calls"
    (shim / "sudo").write_text(
        f'#!/bin/sh\nprintf \'%s\\n\' "$*" >> "{calls}"\nshift 4\n'
        'for path; do chmod -R u+w -- "$path" && rm -rf -- "$path"; done\n'
    )
    (shim / "sudo").chmod(0o755)
    return f"{shim}{os.pathsep}{os.environ['PATH']}", calls


def _image_sudo_allows(command: list[str]) -> bool:
    """Whether the runner image's sudoers file lets the runner user run ``command`` as root.

    As sudo 1.9.9 matches: the binary is named exactly, ``*`` in the arguments also matches ``/`` and spaces, and
    the last entry that matches wins, so a ``!`` entry takes back what an earlier one gave.
    """
    text = DOCKERFILE.read_text(encoding="utf-8")
    written = re.search(
        r"^RUN ((?:[^\n]*\\\n)*?[^\n]*?)> /etc/sudoers\.d/runner-workspace-reset",
        text,
        re.MULTILINE,
    )
    assert written, "the Dockerfile writes no runner sudoers file"
    # The build's own command, without its redirect: what it prints is what the image's file holds.
    lines = subprocess.run(
        ["sh", "-c", written.group(1).replace("\\\n", " ")],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout.splitlines()
    assert lines, written.group(1)
    allowed = False
    for line in lines:
        assert line.startswith(SUDOERS_GRANT), line
        for entry in line.removeprefix(SUDOERS_GRANT).split(", "):
            binary, _, arguments = entry.removeprefix("!").partition(" ")
            if command[0] == binary and fnmatchcase(" ".join(command[1:]), arguments):
                allowed = not entry.startswith("!")
    return allowed


@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a read-only tree")
@pytest.mark.parametrize("prefix", POOLS)
def test_an_entry_the_runner_user_cannot_remove_is_trimmed_through_sudo(
    prefix: str, tmp_path: Path
) -> None:
    home = tmp_path / "actions-runner"
    # The kept pnpm store outlives the job-end clean, so only the trim can remove it.
    store = _aged(home / "_work" / ".pnpm-store", mib=6, age_days=30)
    path, calls = _sudo_stand_in(tmp_path)
    store.chmod(0o500)
    try:
        _run(_hook(prefix, tmp_path), home, PATH=path, **{WORK_LIMIT: "4"})
        assert not store.exists()
        assert calls.read_text().splitlines() == [f"-n /bin/rm -rf -- {store}"]
    finally:
        if store.exists():
            store.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can remove a read-only tree")
@pytest.mark.parametrize("prefix", POOLS)
def test_every_path_the_hook_passes_to_sudo_is_allowed_by_the_image(
    prefix: str, tmp_path: Path
) -> None:
    """The job-end clean, the tool cache trim and the work folder trim, each with an entry only root can remove.

    The hook runs on scratch folders; each recorded path is read back at the place a runner of the pool has it.
    """
    sites = re.findall(
        r"sudo -n (\S+) -rf --",
        _document(prefix)["configs"]["runner-job-completed"]["content"],
    )
    assert sites == ["/bin/rm", "/bin/rm"], "a new sudo call needs its case here"
    tool_dirs = {
        service["environment"].get("AGENT_TOOLSDIRECTORY", f"{WORK}/_tool")
        for service in _document(prefix)["services"].values()
    }
    assert len(tool_dirs) == 1, tool_dirs
    home, tools = tmp_path / "actions-runner", tmp_path / "toolcache"
    checkout = _aged(home / "_work" / "checkout", mib=1, age_days=1)
    store = _aged(home / "_work" / ".pnpm-store", mib=6, age_days=30)
    version = _aged(tools / "Python" / "3.11.0", mib=6, age_days=30)
    locked = (checkout, store, version)
    path, calls = _sudo_stand_in(tmp_path)
    for entry in locked:
        entry.chmod(0o500)
    try:
        _run(
            _hook(prefix, tmp_path),
            home,
            PATH=path,
            RUNNER_TOOL_CACHE=str(tools),
            **{WORK_LIMIT: "4", TOOL_LIMIT: "4"},
        )
        assert not [entry for entry in locked if entry.exists()]
    finally:
        for entry in locked:
            if entry.exists():
                entry.chmod(0o700)

    in_container = [
        line.replace(str(tools), tool_dirs.pop(), 1)
        if str(tools) in line
        else line.replace(str(home), f"{RUNNER_HOME}/actions-runner")
        for line in calls.read_text().splitlines()
    ]
    assert len(in_container) == len(locked), in_container
    refused = [
        line
        for line in in_container
        if not _image_sudo_allows(line.removeprefix("-n ").split(" "))
    ]
    assert not refused


@pytest.mark.parametrize(
    ("paths", "allowed"),
    [
        (["/opt/hostedtoolcache/Python/3.12.10"], True),
        (["/opt/hostedtoolcache/Python/3.12.10", "/etc"], False),
        (["/opt/hostedtoolcache/Python/../../../etc"], False),
        (["/opt/other/Python"], False),
    ],
)
def test_the_tool_cache_entry_takes_one_path_inside_the_tool_cache(
    paths: list[str], allowed: bool
) -> None:
    assert _image_sudo_allows(["/bin/rm", "-rf", "--", *paths]) is allowed


@pytest.mark.parametrize("prefix", POOLS)
def test_volumes_under_their_limit_are_kept(prefix: str, tmp_path: Path) -> None:
    home, tools = tmp_path / "actions-runner", tmp_path / "toolcache"
    store = _aged(home / "_work" / ".pnpm-store", mib=2, age_days=30)
    version = _aged(tools / "Python" / "3.12.0", mib=2, age_days=30)

    _run(
        _hook(prefix, tmp_path),
        home,
        RUNNER_TOOL_CACHE=str(tools),
        **{WORK_LIMIT: "64", TOOL_LIMIT: "64"},
    )

    assert store.is_dir()
    assert version.is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", POOLS)
async def test_the_roll_recreates_one_idle_runner_and_leaves_a_busy_one(
    prefix: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The change way for these volumes: the real roll loop, with the host's answers replaced."""
    handler = HandlerRunnerImageRoll()
    busy, idle = f"{prefix}-1", f"{prefix}-2"
    recreated: list[str] = []
    removed: list[str] = []

    async def prepared(*_args: object) -> str:
        return "sha256:new"

    async def idle_container(
        _request: object, name: str, _org: str
    ) -> tuple[str, str] | None:
        return None if name == busy else ("before", "sha256:old")

    async def not_stopped(_request: object, _name: str) -> None:
        return None

    async def recreate(_request: object, name: str, *_args: object) -> bool:
        recreated.append(name)
        return True

    async def online(*_args: object) -> bool:
        return True

    async def no_pause() -> None:
        return None

    async def set_aside(_request: object, _name: str, previous_id: str) -> None:
        removed.append(previous_id)

    async def no_command(*argv: str, **_kwargs: object) -> tuple[int, str]:
        raise AssertionError(f"the roll ran a command: {argv[0]}")

    monkeypatch.setattr(handler, "_prepare_image", prepared)
    monkeypatch.setattr(handler, "_idle_container", idle_container)
    monkeypatch.setattr(handler, "_stopped_container", not_stopped)
    monkeypatch.setattr(handler, "_recreate", recreate)
    monkeypatch.setattr(handler, "_wait_online", online)
    monkeypatch.setattr(handler, "_retry_pause", no_pause)
    monkeypatch.setattr(handler, "_command", no_command)
    monkeypatch.setattr(handler, "_remove_set_aside", set_aside)
    token = tmp_path / "token"
    token.write_text("fixture-token")
    token.chmod(0o600)

    result = await handler._roll(
        ModelRunnerImageRollRequest(
            host="h051" if prefix == H051_POOL else "h053",
            prefix=prefix,
            repo_root=REPO_ROOT,
            fleet_config=FLEET,
            token_path=token,
            limit=1,
        ),
        targets=(busy, idle, f"{prefix}-3"),
        image_tag="test-image",
        token=b"fixture-token",
        org="Fixture",
        token_vars=("RUNNER_TOKEN",),
    )

    assert result.success is True, result.error_message
    assert recreated == [idle]
    assert removed == ["before"]


# Other writers share these drives, so the check bounds what the declared volumes add, not the whole drive.
# Read 2027-01-01 09:55Z, MiB from `df -BM`: (used, avail, held, moved).
# held is MiB already on the drive inside the folders that back volumes; moved is the rebuild's estimate.
DRIVE_READINGS: dict[tuple[str, str], tuple[int, int, int, int]] = {
    ("h051", "/"): (108457, 189666, 0, 0),
    ("h051", "/data"): (586361, 85292, 0, 0),
    ("h051", "/mnt/h051-nvme"): (677686, 176725, 37659, 0),
    ("h053", "/"): (454873, 75646, 0, -93355),
    ("h053", "/mnt/h053-nvme"): (690836, 200204, 16965, 46656),
    ("h053", "/mnt/h053-nvme2"): (1499789, 281494, 0, 0),
}


def _percent(x: int, used: int, avail: int) -> float:
    return round(100 * x / (used + avail), 1)


def _limit_sum_per_drive() -> dict[tuple[str, str], int]:
    """The limits of the volumes each drive backs, for the pools the fleet declares with runners."""
    sums = dict.fromkeys(DRIVE_READINGS, 0)
    for host in load_runner_fleet_config(FLEET).hosts:
        pools = [(host.runner_name_prefix, host.expected_count)]
        pools += [(p.runner_name_prefix, p.expected_count) for p in host.pools]
        for prefix, count in pools:
            if prefix not in POOLS:
                continue
            for name, volume in _document(prefix)["volumes"].items():
                match = re.fullmatch(rf"{re.escape(prefix)}-(\d+)-.+", name)
                device = (volume.get("driver_opts") or {}).get("device")
                if device is None or match is None or int(match.group(1)) > count:
                    continue
                mounts = [
                    mount
                    for name_of_host, mount in DRIVE_READINGS
                    if name_of_host == host.host
                    and device.startswith(f"{mount.rstrip('/')}/")
                ]
                sums[(host.host, max(mounts, key=len))] += int(
                    volume["labels"][LIMIT_LABEL]
                )
    return sums


def _drive_figures(key: tuple[str, str]) -> tuple[float, float, float, float]:
    used, avail, held, moved = DRIVE_READINGS[key]
    limit_sum = _limit_sum_per_drive()[key]
    return (
        _percent(used, used, avail),
        _percent(used + moved, used, avail),
        _percent(used - held + limit_sum, used, avail)
        if limit_sum
        else _percent(used + moved, used, avail),
        _percent(used + limit_sum, used, avail),
    )


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (("h051", "/"), (36.4, 36.4, 36.4)),
        (("h051", "/data"), (87.3, 87.3, 87.3)),
        (("h051", "/mnt/h051-nvme"), (79.3, 79.3, 79.7)),
        (("h053", "/"), (85.7, 68.1, 68.1)),
        (("h053", "/mnt/h053-nvme"), (77.5, 82.8, 85.8)),
        (("h053", "/mnt/h053-nvme2"), (84.2, 84.2, 84.2)),
    ],
)
def test_the_sum_per_drive_today_after_and_at_the_limits(
    key: tuple[str, str], expected: tuple[float, float, float]
) -> None:
    """Percent of each drive today, after the rebuild and with every declared volume at its limit."""
    assert _drive_figures(key)[:3] == expected


def test_the_h051_fast_drive_stays_under_85_percent_at_the_limits() -> None:
    assert _drive_figures(("h051", "/mnt/h051-nvme"))[3] <= 85

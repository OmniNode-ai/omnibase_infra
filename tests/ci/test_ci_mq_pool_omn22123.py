# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-22123: the reserved merge-queue label ``omnibase-ci-mq`` has declared runners on h051 and h053.

A merge_group job of a private repository asks for ``[self-hosted, omnibase-ci-mq]``. The runners that carried the label
lived on a host now in repair and the fleet declared none, so each job waited 14 to 60 minutes. This file holds what the
declaration must keep true: four runners per compose file (OMN-28604 declares the h053 pool at zero), the reserved label alone (so no pull-request job can take them), a
runner and scratch name of their own, and no change to the ``action`` count the router's floor reads.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.models.model_runner_memory_policy import ModelRunnerMemoryPolicy
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import resolve_runner_compose_defaults

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"
COUNT = 4
# OMN-28604: the runners the fleet declares for each pool. h053 is the slow host and is declared none.
DECLARED = {"h051": COUNT, "h053": 0}
# OMN-19998: the h202 pool is declared and held to its own rules in test_h202_ci_mq_pool_omn19998.py.
H202_MQ = "h202-ci-mq-runner"
RESERVED = {"self-hosted", "omnibase-ci-mq", "linux", "x64", "arch-amd64"}
# host -> (general pool prefix on that host, merge-queue pool prefix, action runners the host declared before OMN-22123)
POOLS = {
    # OMN-25674: h051 declares the 16-runner general pool `hp051-omnibase-ci-runner` beside its multiarch-only pool.
    "h051": ("hp051-ci-runner", "hp051-ci-mq-runner", 16),
    "h053": ("hp053-ci-runner", "hp053-ci-mq-runner", 12),
}


def _compose(prefix: str) -> dict[str, Any]:
    path = DOCKER / f"docker-compose.runners-{prefix}.yml"
    return cast("dict[str, Any]", yaml.safe_load(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("host", sorted(POOLS))
def test_every_merge_queue_runner_carries_the_reserved_label_and_no_shared_one(
    host: str,
) -> None:
    _, prefix, _ = POOLS[host]
    services = _compose(prefix)["services"]
    assert sorted(services) == [f"{prefix}-{n}" for n in range(1, COUNT + 1)]
    for name, service in services.items():
        labels = set(str(service["environment"]["RUNNER_LABELS"]).split(","))
        assert labels == RESERVED, name
        # OMN-23156, OMN-23387: both pools register into the private-only group the host names, never the shared one.
        assert service["environment"]["RUNNER_GROUP"].startswith(
            "${MQ_RUNNER_GROUP:?"
        ), name
        assert "omnibase-ci" not in service["environment"]["RUNNER_GROUP"], name
        assert service["environment"]["ONEX_LANE_HOST"] == host
        assert service["environment"]["RUNNER_NAME"] == name
        assert service["container_name"] == name
        assert f"{name}-creds:" in "".join(service["volumes"][-1:])


@pytest.mark.parametrize("host", sorted(POOLS))
def test_every_named_volume_a_runner_mounts_is_declared_at_the_top_level(
    host: str,
) -> None:
    """Compose refuses a project whose service mounts a named volume the file never declares."""
    _, prefix, _ = POOLS[host]
    document = _compose(prefix)
    declared = set(document.get("volumes", {}))
    mounted = {
        str(v).split(":", 1)[0]
        for s in document["services"].values()
        for v in s["volumes"]
        if isinstance(v, str) and not str(v).startswith(("/", "."))
    }
    expected = {f"{prefix}-{n}-creds" for n in range(1, COUNT + 1)}
    if host in MEMORY_HOSTS:  # OMN-26893: the disk-backed uv cache volume
        expected |= {f"{prefix}-{n}-uv-cache" for n in range(1, COUNT + 1)}
    if host in VOLUME_WORK_HOSTS:  # OMN-28167: the job folder volume
        expected |= {f"{prefix}-{n}-work" for n in range(1, COUNT + 1)}
    assert mounted == expected
    assert mounted <= declared


@pytest.mark.parametrize("host", sorted(POOLS))
def test_every_runner_reads_the_host_timezone_database_read_only(host: str) -> None:
    """The runner image has no tzdata and the merge-group tests resolve ``America/New_York``."""
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        mounts = [
            v
            for v in service["volumes"]
            if isinstance(v, dict) and v.get("target") == "/usr/share/zoneinfo"
        ]
        assert len(mounts) == 1, name
        assert mounts[0]["source"] == "/usr/share/zoneinfo", name
        assert mounts[0]["read_only"] is True, name


# OMN-28167: hosts whose merge-queue runners keep the job folder in a named volume and the rest under a root of their
# own on a fast drive. h051 is not one: see below.
VOLUME_WORK_HOSTS = ("h053",)
MEMORY_HOSTS = ("h051",)
RUNNER_HOME = "/home/runner"
RUNNER_TMPDIR_NAME = "tmp"  # the runner's TMPDIR, a directory of its home
# OMN-26893: the uv cache is a disk-backed named volume, outside the memory-charged tmpfs.
UV_CACHE_TARGET = f"{RUNNER_HOME}/.cache/uv"
# What a runner keeps in memory: the job workspace, TMPDIR and the six package caches (OMN-22123).
IN_MEMORY_TARGETS = {
    f"{RUNNER_HOME}/actions-runner/_work",
    f"{RUNNER_HOME}/{RUNNER_TMPDIR_NAME}",
    f"{RUNNER_HOME}/.cache/pip",
    f"{RUNNER_HOME}/.cache/pre-commit",
    f"{RUNNER_HOME}/.cache/pnpm",
    f"{RUNNER_HOME}/.cache/ms-playwright",
    f"{RUNNER_HOME}/.cache/omni/ci-envs",
    f"{RUNNER_HOME}/.npm",
}
# The only mounts, besides the tmpfs ones, a memory-host runner may have: the socket, its own hooks, the pause directory, the credentials, the
# host table and the timezone database. None is a job directory or a cache.
ALLOWED_BIND_TARGETS = {
    # OMN-24054: the pool's one terraform plugin cache, on the NVMe: a package cache bound to disk, never the data disk.
    f"{RUNNER_HOME}/.cache/terraform-plugins",
    "/var/run/docker.sock",
    "/opt/onex-runner-hooks",
    f"{RUNNER_HOME}/.onex-disk-admission-pause",
    f"{RUNNER_HOME}/.lab-credentials",
    "/etc/onex/lab_run_hosts.yaml",
    # OMN-19311: the settings store reader and the runner-readable store identity copy, both read-only.
    f"{RUNNER_HOME}/.omnibase/.env",
    f"{RUNNER_HOME}/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py",
    "/usr/share/zoneinfo",
    f"{RUNNER_HOME}/.runner-creds",
    UV_CACHE_TARGET,
}


def test_every_pool_has_exactly_one_storage_policy() -> None:
    """A new pool must opt into the volume or memory assertions above and below."""
    assert set(VOLUME_WORK_HOSTS).isdisjoint(MEMORY_HOSTS)
    assert set(VOLUME_WORK_HOSTS) | set(MEMORY_HOSTS) == set(POOLS)


def _bytes(limit: str | int) -> int:
    """Read Compose byte values, including bare bytes and optional ``b`` suffixes."""
    match = re.fullmatch(r"(\d+)([kmg]b?|b)?", str(limit), flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Invalid Compose byte value: {limit!r}")
    unit = (match[2] or "").lower().removesuffix("b")
    return int(match[1]) << {"": 0, "k": 10, "m": 20, "g": 30}[unit]


def _target(volume: Any) -> str:
    """The container path of a short or long volume entry, with the runner home resolved."""
    if isinstance(volume, dict):
        return resolve_runner_compose_defaults(str(volume["target"]))
    parts = resolve_runner_compose_defaults(str(volume)).split(":")
    return parts[1] if len(parts) > 1 else parts[0]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [("10gb", 10 << 30), ("512k", 512 << 10), ("512KB", 512 << 10), (1024, 1024)],
)
def test_compose_byte_values_accept_units_and_bare_bytes(
    limit: str | int,
    expected: int,
) -> None:
    assert _bytes(limit) == expected


@pytest.mark.parametrize(
    ("volume", "expected"),
    [
        ("/cache", "/cache"),
        ("cache:/cache:ro", "/cache"),
        ({"target": "/cache", "read_only": True}, "/cache"),
    ],
)
def test_compose_volume_targets_accept_anonymous_and_read_only_mounts(
    volume: Any,
    expected: str,
) -> None:
    assert _target(volume) == expected


@pytest.mark.parametrize("host", VOLUME_WORK_HOSTS)
def test_job_and_cache_paths_never_alias_the_general_pool_on_the_same_host(
    host: str,
) -> None:
    general, prefix, _ = POOLS[host]

    def own_sources(pool: str) -> set[str]:
        """The folders and volumes a pool's runners write their job folder, TMPDIR and caches to."""
        return {
            str(v).split(":", 1)[0]
            for s in _compose(pool)["services"].values()
            for v in s["volumes"]
            if isinstance(v, str)
            and (
                "/.cache/" in v
                or v.endswith(("/_work", f"/{RUNNER_TMPDIR_NAME}", "/.npm"))
            )
            and "terraform-plugins" not in v
        }

    mq_paths, general_paths = own_sources(prefix), own_sources(general)
    assert mq_paths and not (mq_paths & general_paths)
    assert all(prefix in p for p in mq_paths)
    assert not [p for p in mq_paths if p.startswith("/data/")]


def _ram_dirs(service: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The service-level ``tmpfs:`` entries, container path -> option map."""
    out: dict[str, dict[str, str]] = {}
    for entry in service.get("tmpfs", []):
        path, _, options = resolve_runner_compose_defaults(str(entry)).partition(":")
        out[path] = {
            o.partition("=")[0]: o.partition("=")[2] for o in options.split(",") if o
        }
    return out


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_every_merge_queue_job_directory_is_a_tmpfs_and_no_disk_path_is_bound(
    host: str,
) -> None:
    """OMN-22123, operator RULING 2026-11-04T07:03:44Z: the queue runners run on the memory drive, not the data disk.

    Work, TMPDIR and the six caches are tmpfs mounts of the container, each with a size ceiling, so a recreate cannot
    bring a disk directory back and no host unit has to recreate a path after a reboot. Every other mount is one the
    runner needs and none of them is a job directory or a cache.
    """
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        ram = _ram_dirs(service)
        assert set(ram) == IN_MEMORY_TARGETS, name
        for target, options in ram.items():
            assert options.get("size"), (name, target)
        mounts = {_target(v) for v in service["volumes"]}
        assert not (mounts & IN_MEMORY_TARGETS), name
        assert mounts <= ALLOWED_BIND_TARGETS, (name, mounts - ALLOWED_BIND_TARGETS)
        text = repr(service["volumes"])
        assert "/data/scratch" not in text and "/mq-" not in text, name


STORE_MOUNT_TARGETS = {
    f"{RUNNER_HOME}/.omnibase/.env",
    f"{RUNNER_HOME}/.omnibase/runners/src/omnibase_infra/nodes/node_setup_local_provision_effect/runtime_host_store_env.py",
}


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_every_merge_queue_runner_mounts_the_settings_store_reader_and_identity(
    host: str,
) -> None:
    """OMN-19311: a queue runner job reads its settings from the store, so both store mounts are on every service."""
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        mounts = {_target(v) for v in service["volumes"]}
        assert mounts >= STORE_MOUNT_TARGETS, (name, STORE_MOUNT_TARGETS - mounts)


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_every_in_memory_directory_allows_exec(host: str) -> None:
    """Docker mounts a tmpfs noexec unless ``exec`` is given, and the workspace holds interpreters and extensions.

    Measured 2026-11-04 on the first in-memory runners: ``./python: Permission denied`` in setup-python and an
    ImportError loading pydantic_core's shared object turned both merge groups red.
    """
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        ram = _ram_dirs(service)
        assert set(ram) == IN_MEMORY_TARGETS, name
        for target, options in ram.items():
            assert "exec" in options and "noexec" not in options, (name, target)


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_the_job_directories_leave_the_free_space_the_lane_probe_requires(
    host: str,
) -> None:
    """The repository's tests run the lane probe, which refuses a volume with under 10 GiB free: ``disk free 8.0G < 10G``.

    Measured 2026-11-04 on the first in-memory runners, whose workspace was an 8 GiB tmpfs. A tmpfs size is a ceiling and
    the memory limit bounds what it holds, so the workspace and TMPDIR are sized well past the bar.
    """
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        ram = _ram_dirs(service)
        for target in (
            f"{RUNNER_HOME}/actions-runner/_work",
            f"{RUNNER_HOME}/{RUNNER_TMPDIR_NAME}",
        ):
            assert _bytes(ram[target]["size"]) >= 12 << 30, (name, target)


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_the_cpu_quota_matches_the_slower_host_cores(host: str) -> None:
    """A shard on h051 ran 15 to 19 minutes against 5 to 8 on the primary host with the same 2.0 quota.

    The disk read idle, the runner cgroups were throttled in over half their periods, and the same test file ran 2.5 times
    slower on the Ivy Bridge Xeon than on the primary host's Ryzen, so the pool is given more of the host's 80 threads.
    """
    _, prefix, _ = POOLS[host]
    for name, service in _compose(prefix)["services"].items():
        assert float(service["cpus"]) >= 4.0, name


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_the_memory_limit_covers_the_tmpfs_working_set_it_is_charged_for(
    host: str,
) -> None:
    """A tmpfs page is charged to the container, so the limit must hold the workspace beside the job's own memory.

    Measured 2026-11-04 on h051: a shard holds 3.2 to 3.5 GiB in its job workspace and the old 4 GiB limit was reached
    4400 to 6200 times per runner. Budget the general pool's job memory plus 4 GiB for that measured workspace,
    rounded up to a whole GiB. The tmpfs sizes are independent ceilings, not simultaneous reservations; the memory
    limit bounds their combined working set and the job. Equal swap and memory limits prevent swapping to disk.
    """
    general, prefix, _ = POOLS[host]
    # OMN-28045: the general pool's limit is the node contract default, not a literal in its Compose file.
    job_memory = ModelRunnerMemoryPolicy.from_contract().containers[general].limit_bytes
    measured_workspace_budget = 4 << 30
    for name, service in _compose(prefix)["services"].items():
        limit = _bytes(service["mem_limit"])
        assert limit >= max(10 << 30, job_memory + measured_workspace_budget), name
        assert _bytes(service["memswap_limit"]) == limit, name


def test_the_fleet_declares_the_merge_queue_runners_of_each_host() -> None:
    config = load_runner_fleet_config(FLEET)
    for host_name, (_, prefix, _) in POOLS.items():
        host = config.host_of_runner(f"{prefix}-{COUNT}")
        assert host is not None and host.host == host_name
        assert host.declared_count("merge-queue") == DECLARED[host_name]
    document = yaml.safe_load(FLEET.read_text(encoding="utf-8"))
    declared = [
        pool
        for row in document["hosts"]
        for pool in row.get("pools", [])
        if "merge-queue" in pool["classes"] and pool["runner_name_prefix"] != H202_MQ
    ]
    assert sorted(p["runner_name_prefix"] for p in declared) == sorted(
        prefix for _, prefix, _ in POOLS.values()
    )
    assert all(p["classes"] == ["merge-queue"] for p in declared)


def test_the_merge_queue_pools_move_no_other_class_count() -> None:
    """``merge-queue`` is its own class, so the ``action`` floor and the verify counts read what they read before."""
    config = load_runner_fleet_config(FLEET)
    for host_name, (_, _, action) in POOLS.items():
        host = next(h for h in config.hosts if h.host == host_name)
        assert host.declared_count("merge-queue") == DECLARED[host_name]
        assert host.declared_count("action") == action
        assert host.declared_count("verify") == 0


def _merge_queue_hosts(document: dict[str, Any]) -> set[str]:
    """The hosts that are declared at least one runner of the ``merge-queue`` class; a pool at zero counts no host."""
    return {
        str(row["host"])
        for row in document["hosts"]
        for pool in row.get("pools", [])
        if "merge-queue" in pool["classes"] and pool["expected_count"] > 0
    }


def _assert_spans_two_hosts(document: dict[str, Any]) -> None:
    hosts = _merge_queue_hosts(document)
    assert len(hosts) >= 2, f"merge-queue runners resolve to {sorted(hosts)}"


def _h202_host(document: dict[str, Any]) -> str:
    return next(
        str(row["host"])
        for row in document["hosts"]
        for pool in row.get("pools", [])
        if pool["runner_name_prefix"] == H202_MQ
    )


def test_the_merge_queue_runners_are_declared_on_at_least_two_hosts() -> None:
    """OMN-23387 AC1: every merge-queue runner of a private repository sat on h053 on 2026-11-09; the declaration spans two hosts."""
    document = yaml.safe_load(FLEET.read_text(encoding="utf-8"))
    _assert_spans_two_hosts(document)
    assert _merge_queue_hosts(document) == {"h051", _h202_host(document)}


def test_a_merge_queue_declaration_on_one_host_is_refused() -> None:
    """The failing control: the same fleet with the h051 pool removed resolves the merge-queue label to one host."""
    document = yaml.safe_load(FLEET.read_text(encoding="utf-8"))
    for row in document["hosts"]:
        if row["host"] == "h051":
            row["pools"] = [
                p for p in row["pools"] if "merge-queue" not in p["classes"]
            ]
    one_host = re.escape(f"resolve to ['{_h202_host(document)}']")
    with pytest.raises(AssertionError, match=one_host):
        _assert_spans_two_hosts(document)


@pytest.mark.parametrize("host", MEMORY_HOSTS)
def test_the_uv_cache_is_a_disk_named_volume_outside_every_tmpfs(host: str) -> None:
    """OMN-26893: a uv cache inside the tmpfs counts against the memory limit and its growth kills validator shards.

    UV_CACHE_DIR names a per-runner named volume (docker-managed disk) that is no tmpfs target and not under one.
    """
    _, prefix, _ = POOLS[host]
    compose = _compose(prefix)
    for name, service in compose["services"].items():
        env = service["environment"]
        cache = resolve_runner_compose_defaults(str(env["UV_CACHE_DIR"]))
        assert cache == UV_CACHE_TARGET, name
        sources = {
            _target(v): str(v).split(":")[0]
            for v in service["volumes"]
            if isinstance(v, str)
        }
        volume = sources.get(UV_CACHE_TARGET)
        assert volume == f"{name}-uv-cache", name
        assert compose["volumes"][volume]["name"] == volume, name
        for target in _ram_dirs(service):
            assert not (cache == target or cache.startswith(target + "/")), (
                name,
                target,
            )
        assert service["mem_limit"] == "32g", name

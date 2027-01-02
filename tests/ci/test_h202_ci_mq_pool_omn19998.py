# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the 32-core, 60 GiB lab host h202 carries a four-runner merge-queue pool.

The merge-queue label ``omnibase-ci-mq`` had eight runners on two hosts, all busy, and its queue sat 15 to 30 minutes per
rebuild. h202 read 32 cores, load 7 to 10 and 34 GiB available with its model server and both lab lanes running, and carried
no merge-queue runner. This file holds what the declaration must keep true: four runners under the reserved label and the
private-only group (so no pull-request job can take them), a runner, scratch and volume name of their own that never alias
the general CI pool on the same host, and the shared ``omnirunners.slice`` raised by exactly the pool's
limits so the model server and the lanes keep the memory they were sized against, with no change to the ``action`` count
the router's floor reads.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    ModelRunnerFleetConfig,
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, resolve_runner_compose_defaults

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"
POOLS_DIR = DOCKER / "runners" / "systemd" / "pools"
PREFIX = "h202-ci-mq-runner"
# The host row that declares the pool, and its general (``action``) pool, whose compose and slice files the pool shares the host with.
_ROW = next(
    h
    for h in load_runner_fleet_config(FLEET).hosts
    if PREFIX in {p.runner_name_prefix for p in h.pools}
)
GENERAL = next(p.runner_name_prefix for p in _ROW.pools if "action" in p.classes)
COUNT = 4
JOB_ROOT = "/scratch/runners/merge-queue"
CACHE_ROOT = "/data/runners/merge-queue/shared-cache"
GIB = 1 << 30
RESERVED = {"self-hosted", "omnibase-ci-mq", "linux", "x64", "arch-amd64"}
DOCKER_GID = "984"  # getent group docker on the host, read 2026-12-19


def _compose(prefix: str) -> dict[str, Any]:
    path = DOCKER / f"docker-compose.runners-{prefix}.yml"
    return cast("dict[str, Any]", yaml.safe_load(path.read_text(encoding="utf-8")))


def _bytes(limit: str | int) -> int:
    match = re.fullmatch(r"(\d+)([kmg]?)b?", str(limit), flags=re.IGNORECASE)
    assert match is not None, limit
    return int(match[1]) << {"": 0, "k": 10, "m": 20, "g": 30}[match[2].lower()]


def _target(volume: Any) -> str:
    if isinstance(volume, dict):
        return resolve_runner_compose_defaults(str(volume["target"]))
    parts = resolve_runner_compose_defaults(str(volume)).split(":")
    return parts[1] if len(parts) > 1 else parts[0]


def _source(volume: Any) -> str:
    if isinstance(volume, dict):
        return str(volume["source"])
    return str(volume).split(":", 1)[0]


def _slice(prefix: str) -> dict[str, str]:
    text = (POOLS_DIR / prefix / "omnirunners.slice").read_text(encoding="utf-8")
    return dict(re.findall(r"^(\w+)=(\S+)$", text, flags=re.MULTILINE))


def test_the_fleet_declares_four_merge_queue_runners_on_h202_beside_its_other_pools() -> (
    None
):
    row = _ROW
    pool = next(p for p in row.pools if p.runner_name_prefix == PREFIX)
    assert pool.expected_count == COUNT
    assert pool.classes == ("merge-queue",)
    assert {p.runner_name_prefix for p in row.pools} >= {GENERAL, PREFIX}
    assert row.declared_count("merge-queue") == COUNT


def test_the_pool_adds_nothing_to_the_action_fleet() -> None:
    """Class ``merge-queue`` counts toward no other class, so the router's degraded floor does not move."""
    document = yaml.safe_load(FLEET.read_text(encoding="utf-8"))
    config = ModelRunnerFleetConfig.model_validate(document)
    row = next(h for h in document["hosts"] if h["host"] == _ROW.host)
    row["pools"] = [p for p in row["pools"] if p["runner_name_prefix"] != PREFIX]
    without = ModelRunnerFleetConfig.model_validate(document)
    assert config.declared_total("action") == without.declared_total("action")
    assert (
        config.declared_total("merge-queue")
        == without.declared_total("merge-queue") + COUNT
    )


def test_every_runner_carries_the_reserved_label_and_the_private_group() -> None:
    services = _compose(PREFIX)["services"]
    assert sorted(services) == [f"{PREFIX}-{n}" for n in range(1, COUNT + 1)]
    for name, service in services.items():
        env = service["environment"]
        assert set(str(env["RUNNER_LABELS"]).split(",")) == RESERVED, name
        assert env["RUNNER_GROUP"].startswith("${MQ_RUNNER_GROUP:?"), name
        assert "omnibase-ci" not in env["RUNNER_GROUP"], name
        assert env["ONEX_LANE_HOST"] == "h202"
        assert env["RUNNER_NAME"] == name
        assert service["container_name"] == name
        assert service["group_add"] == [DOCKER_GID], name
        assert service["cgroup_parent"] == "omnirunners.slice", name
        assert f"{name}-creds:" in "".join(service["volumes"][-1:]), name


def test_every_runner_reads_the_host_timezone_database_read_only() -> None:
    for name, service in _compose(PREFIX)["services"].items():
        mounts = [
            v
            for v in service["volumes"]
            if isinstance(v, dict) and v.get("target") == "/usr/share/zoneinfo"
        ]
        assert len(mounts) == 1, name
        assert mounts[0]["source"] == "/usr/share/zoneinfo", name
        assert mounts[0]["read_only"] is True, name


def test_every_named_volume_a_runner_mounts_is_declared() -> None:
    document = _compose(PREFIX)
    mounted = {
        str(v).split(":", 1)[0]
        for s in document["services"].values()
        for v in s["volumes"]
        if isinstance(v, str) and not str(v).startswith(("/", ".", "$"))
    }
    assert mounted == {f"{PREFIX}-{n}-creds" for n in range(1, COUNT + 1)}
    assert mounted <= set(document.get("volumes", {}))


def test_job_directories_are_on_the_second_disk_and_never_alias_the_general_pool() -> (
    None
):
    mq_paths: set[str] = set()
    for n in range(1, COUNT + 1):
        service = _compose(PREFIX)["services"][f"{PREFIX}-{n}"]
        assert "tmpfs" not in service
        work = [v for v in service["volumes"] if _target(v).endswith("/_work")]
        scratch = "tmp"  # the runner's TMPDIR directory name, a sibling of work
        tmp = [
            v for v in service["volumes"] if _target(v) == f"{RUNNER_HOME}/{scratch}"
        ]
        assert [_source(v) for v in work] == [f"{JOB_ROOT}/{n}/work"]
        assert [_source(v) for v in tmp] == [f"{JOB_ROOT}/{n}/{scratch}"]
        mq_paths |= {
            _source(v)
            for v in service["volumes"]
            if _source(v).startswith(("/data/runners/", "/scratch/runners/"))
        }
    general_paths = {
        _source(v)
        for s in _compose(GENERAL)["services"].values()
        for v in s["volumes"]
        if _source(v).startswith(("/data/runners/", "/scratch/runners/"))
    }
    assert mq_paths
    assert mq_paths.isdisjoint(general_paths)
    assert all(
        p.startswith(CACHE_ROOT + "/")
        for p in mq_paths
        if p.startswith("/data/runners/")
    )


def test_the_limits_stay_inside_the_shared_slice_and_the_host() -> None:
    services = _compose(PREFIX)["services"].values()
    memory = sum(_bytes(s["mem_limit"]) for s in services)
    assert memory == COUNT * 4 * GIB
    for service in services:
        # The slice sets MemorySwapMax=0, so a swap allowance in the compose file would promise what the slice refuses.
        assert _bytes(service["memswap_limit"]) == _bytes(service["mem_limit"])
        assert float(service["cpus"]) == 2.0
    # Eight of the host's 32 cores at most.
    assert sum(float(s["cpus"]) for s in services) <= 8


def test_the_one_slice_grows_by_exactly_the_pools_limits() -> None:
    """The host has one ``omnirunners.slice``; the general pool's file is the one the deploy installs and reads back.

    The canonical-file-shape ratchet refuses a new scheduled-unit file, so the merge-queue pool declares no slice of its
    own (its deploy then installs none) and the general pool's file carries the pool's 16 GiB.
    """
    assert not (POOLS_DIR / PREFIX).exists()
    values = _slice(GENERAL)
    pool_limits = COUNT * 4
    assert values["MemoryHigh"] == f"{20 + pool_limits}G"
    assert values["MemoryMax"] == f"{24 + pool_limits}G"
    assert values["MemorySwapMax"] == "0"
    assert values["CPUWeight"] == "25"


def test_the_pool_declares_its_memory_need() -> None:
    needs = yaml.safe_load(
        (REPO_ROOT / "config" / "service_memory_needs.yaml").read_text(encoding="utf-8")
    )["services"]
    assert needs["h202-ci-mq-runner"]["need_mib"] == 4096

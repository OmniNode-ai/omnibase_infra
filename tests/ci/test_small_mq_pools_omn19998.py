# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: two 7 GiB lab hosts carry small merge-queue pools, so the queue rests on more than two hosts.

The merge-queue label ``omnibase-ci-mq`` had runners on two large hosts. Two more machines had spare cores and no runners:
one with 8 cores and 7 GiB (two runners declared) and one with 4 cores and 7 GiB (one runner). This file holds what the
declaration must keep true: the reserved label alone (no pull-request job can land there), the private-only group read from
``MQ_RUNNER_GROUP``, limits that leave the host room for itself and for the job containers the runners start through the
docker socket, job directories on disk under the root the host row declares (a 7 GiB host cannot hold them in memory), no
mount of anything the settings store or the lab provisions (these hosts have neither), and no change to the ``action`` count
the router's floor reads.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.ci._runner_compose_text import RUNNER_HOME, resolve_runner_compose_defaults

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER = REPO_ROOT / "docker"
FLEET = REPO_ROOT / "config" / "runner_fleet.yaml"
RESERVED = {"self-hosted", "omnibase-ci-mq", "linux", "x64", "arch-amd64"}
GIB = 1 << 30
HOST_RAM = 7 * GIB
# What the host keeps for itself, the docker daemon and the job containers started through the socket.
HOST_RESERVE = 2 * GIB
HOST_CORES = {"omnidad": 8, "omni-minipc1": 4}
# host -> (runner_name_prefix, declared count, docker group GID read on the host 2026-12-19)
POOLS = {
    "omnidad": ("omnidad-ci-mq-runner", 2, "984"),
    "omni-minipc1": ("omni-minipc1-ci-mq-runner", 1, "982"),
}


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


@pytest.mark.parametrize("host", sorted(POOLS))
def test_the_fleet_declares_the_host_with_its_merge_queue_pool(host: str) -> None:
    prefix, count, _ = POOLS[host]
    row = next(h for h in load_runner_fleet_config(FLEET).hosts if h.host == host)
    assert row.arch.value == "amd64"
    assert row.runner_name_prefix == prefix
    assert row.expected_count == count
    assert row.classes == ("merge-queue",)
    assert row.pools == ()
    # The deploy preparation effect creates each runner's directories runner-owned under this root (row prefix == pool).
    assert row.job_dir_host_root == f"/var/lib/onex/runners/{prefix}"


def test_the_pools_add_no_runner_to_the_action_fleet_and_one_merge_queue_runner_each() -> (
    None
):
    config = load_runner_fleet_config(FLEET)
    new = [h for h in config.hosts if h.host in POOLS]
    assert len(new) == len(POOLS)
    assert all(h.declared_count("action") == 0 for h in new)
    assert sum(h.declared_count("merge-queue") for h in new) == sum(
        count for _, count, _ in POOLS.values()
    )
    before = sum(
        h.declared_count("action") for h in config.hosts if h.host not in POOLS
    )
    assert config.declared_total("action") == before


@pytest.mark.parametrize("host", sorted(POOLS))
def test_every_runner_carries_the_reserved_label_and_the_private_group(
    host: str,
) -> None:
    prefix, count, _ = POOLS[host]
    services = _compose(prefix)["services"]
    assert sorted(services) == [f"{prefix}-{n}" for n in range(1, count + 1)]
    for name, service in services.items():
        env = service["environment"]
        assert set(str(env["RUNNER_LABELS"]).split(",")) == RESERVED, name
        assert env["RUNNER_GROUP"].startswith("${MQ_RUNNER_GROUP:?"), name
        assert env["GITHUB_ORG_URL"].startswith("${GITHUB_ORG_URL:?"), name
        assert env["RUNNER_NAME"] == name
        assert service["container_name"] == name
        assert service["group_add"] == [POOLS[host][2]], name


@pytest.mark.parametrize("host", sorted(POOLS))
def test_the_limits_leave_the_host_room_for_itself(host: str) -> None:
    prefix, _, _ = POOLS[host]
    services = _compose(prefix)["services"].values()
    memory = sum(_bytes(s["mem_limit"]) for s in services)
    assert memory <= HOST_RAM - HOST_RESERVE, memory / GIB
    for service in services:
        # No swap: a thrashing 7 GiB host serves nothing, an OOM-killed job reruns.
        assert _bytes(service["memswap_limit"]) == _bytes(service["mem_limit"])
        assert float(service["cpus"]) > 0
    assert sum(float(s["cpus"]) for s in services) <= HOST_CORES[host] - 1


@pytest.mark.parametrize("host", sorted(POOLS))
def test_job_directories_are_on_disk_under_the_declared_root_and_nothing_is_a_tmpfs(
    host: str,
) -> None:
    prefix, count, _ = POOLS[host]
    root = f"/var/lib/onex/runners/{prefix}"
    for n in range(1, count + 1):
        service = _compose(prefix)["services"][f"{prefix}-{n}"]
        assert "tmpfs" not in service
        work = [v for v in service["volumes"] if _target(v).endswith("/_work")]
        scratch = "tmp"  # the runner's TMPDIR directory name, a sibling of work
        tmp = [
            v for v in service["volumes"] if _target(v) == f"{RUNNER_HOME}/{scratch}"
        ]
        assert [_source(v) for v in work] == [f"{root}/{n}/work"]
        assert [_source(v) for v in tmp] == [f"{root}/{n}/{scratch}"]
        binds = [
            _source(v)
            for v in service["volumes"]
            if _source(v).startswith("/var/lib/onex/")
        ]
        assert binds and all(b.startswith(f"{root}/{n}/") for b in binds)


@pytest.mark.parametrize("host", sorted(POOLS))
def test_every_named_volume_a_runner_mounts_is_declared(host: str) -> None:
    prefix, count, _ = POOLS[host]
    document = _compose(prefix)
    mounted = {
        str(v).split(":", 1)[0]
        for s in document["services"].values()
        for v in s["volumes"]
        if isinstance(v, str) and not str(v).startswith(("/", ".", "$"))
    }
    assert mounted == {f"{prefix}-{n}-creds" for n in range(1, count + 1)}
    assert mounted <= set(document.get("volumes", {}))


@pytest.mark.parametrize("host", sorted(POOLS))
def test_the_pool_mounts_nothing_the_store_or_the_lab_provisions(host: str) -> None:
    """These hosts hold no settings store identity, lab host table or lab credential, so the compose names none."""
    prefix, _, _ = POOLS[host]
    text = (DOCKER / f"docker-compose.runners-{prefix}.yml").read_text(encoding="utf-8")
    for absent in (
        "RUNNER_LAB_HOST_TABLE",
        "RUNNER_STORE_READER",
        "RUNNER_STORE_BOOTSTRAP",
        "runtime_host_store_env.py",
        "lab-credentials",
        "LOCAL_LLM_SHARED_SECRET",
        "cgroup_parent",
    ):
        assert absent not in text, absent
    for name, service in _compose(prefix)["services"].items():
        targets = {_target(v) for v in service["volumes"]}
        assert "/opt/onex-runner-hooks" in targets, name
        assert f"{RUNNER_HOME}/.onex-disk-admission-pause" in targets, name
        assert "/usr/share/zoneinfo" in targets, name
        assert "/var/run/docker.sock" in targets, name

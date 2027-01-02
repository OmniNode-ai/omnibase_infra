# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28167: a fresh test-stack broker allocates little disk per partition.

Redpanda preallocates the active segment of every partition in
``segment_fallocation_step`` chunks (32 MiB by default), so a stack that
creates thousands of partitions reserves tens of GiB while holding almost no
data. ``docker/docker-compose.e2e.yml`` declares a small step. This test starts
the broker of that file as its own compose project, writes one record to every
partition of a topic, and reads the allocated size of the topic from the disk.
The project's containers, network and volumes are removed at the end.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

COMPOSE_FILE = Path(__file__).parents[3] / "docker" / "docker-compose.e2e.yml"
PARTITIONS = 8
# 32 MiB per partition without the declared step, about 1 MiB with it.
MAX_KIB_PER_PARTITION = 4 * 1024

# The stack publishes fixed host ports by default. Nothing here connects from
# the host, so publish none and collide with nothing.
NO_HOST_PORTS = "services:\n  redpanda:\n    ports: !reset []\n"


def _compose_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(
            ["docker", "info"], check=False, capture_output=True, timeout=60
        ).returncode
        == 0
    )


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _compose_available(), reason="a docker daemon is required to start a broker"
    ),
]


def _run(argv: list[str], env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        argv, check=False, capture_output=True, text=True, timeout=600, env=env
    )
    assert result.returncode == 0, f"{argv}\n{result.stdout}\n{result.stderr}"
    return result.stdout


@pytest.fixture
def fresh_broker(tmp_path: Path) -> Iterator[str]:
    """Start the compose file's broker alone, under names no other stack uses."""
    project = f"omn28167-{uuid.uuid4().hex[:10]}"
    override = tmp_path / "no-host-ports.yml"
    override.write_text(NO_HOST_PORTS)
    # Container, network and volume names are global to the daemon, and compose
    # reads the whole file for one service: give every one of them this run's name.
    declared = re.findall(
        r"\$\{(OMNIBASE_INFRA_[A-Z_]+)", COMPOSE_FILE.read_text(encoding="utf-8")
    )
    env = {
        **os.environ,
        **{name: f"{project}-{name.lower()}" for name in declared},
        "COMPOSE_PROJECT_NAME": project,
        "OMNIBASE_INFRA_COMPOSE_PROJECT": project,
        "OMNIBASE_INFRA_REDPANDA_CONTAINER": f"{project}-redpanda",
    }
    compose = ["docker", "compose", "-p", project]
    compose += ["-f", str(COMPOSE_FILE), "-f", str(override)]
    try:
        _run([*compose, "up", "-d", "--wait", "redpanda"], env)
        yield f"{project}-redpanda"
    finally:
        _run([*compose, "down", "-v", "--remove-orphans"], env)
        label = f"label=com.docker.compose.project={project}"
        assert _run(["docker", "volume", "ls", "-q", "--filter", label]) == ""


def test_fresh_stack_allocates_little_disk_per_partition(fresh_broker: str) -> None:
    broker = ["docker", "exec", fresh_broker]
    topic = "omn28167-allocated-size"
    _run([*broker, "rpk", "topic", "create", topic, "-p", str(PARTITIONS)])
    for partition in range(PARTITIONS):
        _run(
            [
                *broker,
                "bash",
                "-c",
                f"echo one | rpk topic produce {topic} -p {partition}",
            ]
        )

    # `du` counts allocated blocks, so preallocated space is included.
    size = _run([*broker, "du", "-sk", f"/var/lib/redpanda/data/kafka/{topic}"])
    allocated_kib = int(size.split()[0])
    logs = _run(
        [*broker, "find", f"/var/lib/redpanda/data/kafka/{topic}", "-name", "*.log"]
    ).split()

    assert len(logs) == PARTITIONS, logs
    assert 0 < allocated_kib <= PARTITIONS * MAX_KIB_PER_PARTITION, (
        f"{PARTITIONS} one-record partitions hold {allocated_kib} KiB"
    )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26566: the stability broker's memory dial must cover its partitions.

On 2026-12-04 OMN-26924 lowered the stability broker's ``--memory`` from 12G to
4G with only a comment to watch restarts. With 9165 partitions on one shard that
is 0.46 MB per partition; the judge broker proves 1.3 MB. Seastar aborted the
process (exit 139, RestartCount 15 since 07:18Z on 2026-12-13), about every 20
minutes, and every proof against the stability runtime read red for no product
reason. These tests hold the dial to the proven floor under the partition count
the compose declares in the ``com.omninode.expected-partitions`` label.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from tests.unit.docker.test_ci_bus_broker_isolation_omn18691 import _load
from tests.unit.docker.test_ci_bus_redpanda_memory_budget import _gib

pytestmark = [pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[3]
(STABILITY,) = (ROOT / "docker").glob("docker-compose.stability-t*.yml")

#: MB per partition the judge broker serves on (1537 partitions on 2G).
MIN_MB_PER_PARTITION = 1.3
PARTITIONS_LABEL = "com.omninode.expected-partitions"
_DEFAULT = re.compile(r"\$\{STABILITY_TEST_REDPANDA_MEMORY:-([0-9.]+[BKMGT]?)\}")


def mb_per_partition(memory: str, partitions: int) -> float:
    """Memory per partition in MB for a Seastar size and a partition count."""
    assert partitions > 0, "the declared partition count must be positive"
    return _gib(memory) * 1024 / partitions


def _services() -> dict[str, Any]:
    services = _load(STABILITY)["services"]
    assert isinstance(services, dict)
    return services


def _default_of(value: str) -> str:
    match = _DEFAULT.fullmatch(value)
    assert match, f"expected ${{STABILITY_TEST_REDPANDA_MEMORY:-<size>}}, got {value!r}"
    return match.group(1)


def _broker_memory_default() -> str:
    command = [str(token) for token in _services()["redpanda"]["command"]]
    return _default_of(command[command.index("--memory") + 1])


def _declared_partitions() -> int:
    labels = _services()["redpanda"]["labels"]
    if isinstance(labels, dict):
        return int(labels[PARTITIONS_LABEL])
    for entry in labels:
        match = re.fullmatch(
            rf"{re.escape(PARTITIONS_LABEL)}\s*[=:]\s*\"?(\d+)\"?", str(entry)
        )
        if match:
            return int(match.group(1))
    raise AssertionError(f"the stability broker must declare {PARTITIONS_LABEL}")


def test_memory_per_partition_meets_the_proven_floor() -> None:
    """The default dial gives every declared partition at least 1.3 MB."""
    memory, partitions = _broker_memory_default(), _declared_partitions()
    assert mb_per_partition(memory, partitions) >= MIN_MB_PER_PARTITION, (
        f"{memory} over {partitions} partitions is "
        f"{mb_per_partition(memory, partitions):.2f} MB each, below "
        f"{MIN_MB_PER_PARTITION} MB"
    )


def test_partition_cap_profile_follows_the_broker_dial() -> None:
    """The partition-cap job sizes against the same default as the broker."""
    env = _services()["redpanda-partition-cap"]["environment"]
    profile = env["REDPANDA_PROFILE_MEMORY"]
    assert _gib(_default_of(profile)) == _gib(_broker_memory_default())


@pytest.mark.parametrize(
    ("memory", "partitions", "expected", "ok"),
    [
        ("12G", 9165, 1.341, True),
        ("4G", 9165, 0.447, False),
        ("2G", 1537, 1.332, True),
    ],
)
def test_mb_per_partition_helper(
    memory: str, partitions: int, expected: float, ok: bool
) -> None:
    """Positive and negative control for the floor check itself."""
    value = mb_per_partition(memory, partitions)
    assert value == pytest.approx(expected, abs=0.005)
    assert (value >= MIN_MB_PER_PARTITION) is ok

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev broker serves its partitions on enough shards (OMN-21430).

On 2026-12-09 the dev broker (``omnibase-infra-redpanda``, v25.2.14, ``--smp 1``,
3603 partitions) had segfaulted ten times since 12-06, the last at 14:42:02Z, in
the one shard that held every partition. The broker-load reading
(``node_broker_load_reading_effect``) bars one shard at 1000 partitions, so 3603
partitions need ``ceil(3603 / 1000) = 4`` shards. These tests hold the dev
broker's ``--smp`` to that count in the two dev compose files and the catalog.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from tests.unit.docker.test_dev_broker_image_pin_omn17427 import _load

pytestmark = [pytest.mark.unit]

DOCKER_DIR = Path(__file__).resolve().parents[3] / "docker"
PARTITIONS = 3603
MAX_PARTITIONS_PER_SHARD = 1000
SHARDS_NEEDED = math.ceil(PARTITIONS / MAX_PARTITIONS_PER_SHARD)


def _smp(command: list[str]) -> int:
    flags = [c for c in command if c.startswith("--smp")]
    assert len(flags) == 1, f"expected one --smp flag, found {flags}"
    return int(flags[0].split()[1])


def test_shard_count_follows_the_bar() -> None:
    assert SHARDS_NEEDED == 4


@pytest.mark.parametrize(
    "compose", ["docker-compose.infra.yml", "docker-compose.dev-lane.yml"]
)
def test_dev_compose_broker_runs_the_shards_the_reading_asks_for(compose: str) -> None:
    broker = _load(DOCKER_DIR / compose)["services"]["redpanda"]
    assert _smp(broker["command"]) == SHARDS_NEEDED


def test_catalog_dev_broker_runs_the_shards_the_reading_asks_for() -> None:
    catalog = yaml.safe_load(
        (DOCKER_DIR / "catalog/services/redpanda.yaml").read_text()
    )
    assert _smp(catalog["command"]) == SHARDS_NEEDED

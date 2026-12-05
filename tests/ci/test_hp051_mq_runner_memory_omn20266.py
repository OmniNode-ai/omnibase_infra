# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20266: the h051 merge-queue runners carry a 32g memory limit with no swap.

The four runners were OOM-killed 379 times at 10g and the resulting host memory pressure refused every lane on h051
(report of 2026-12-05). Raising the limit live to 32g took host PSI from 6.39 to 0.00 with no new kills; this pins the
declared compose to that value. The test renders the compose through ``docker compose config``-equivalent YAML
anchor resolution, so it reads the limit each service actually receives from the ``x-runner-base`` anchor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = pytest.mark.unit

COMPOSE = (
    Path(__file__).resolve().parents[2]
    / "docker"
    / "docker-compose.runners-hp051-ci-mq-runner.yml"
)
PREFIX = "hp051-ci-mq-runner"
LIMIT = "32g"


def _services() -> dict[str, dict[str, Any]]:
    document = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    return cast("dict[str, dict[str, Any]]", document["services"])


def test_every_mq_runner_is_limited_to_32g_of_memory() -> None:
    services = _services()
    assert sorted(services) == [f"{PREFIX}-{n}" for n in range(1, 5)]
    for name, service in services.items():
        assert service["mem_limit"] == LIMIT, name


def test_every_mq_runner_has_no_swap_headroom() -> None:
    for name, service in _services().items():
        assert service["memswap_limit"] == service["mem_limit"], name

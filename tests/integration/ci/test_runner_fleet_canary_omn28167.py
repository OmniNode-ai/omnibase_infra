# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The declared general-label count, through the fleet model and the canary (OMN-28167)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_pool import (
    ModelRunnerFleetPool,
)
from tests.ci.test_runner_listener_liveness import (
    FLEET_CONFIG,
    _declared_action_pools,
    _multi_pool_payload,
    _run_canary,
)

pytestmark = pytest.mark.integration


def test_the_fleet_declaration_loads_and_keeps_its_runner_counts() -> None:
    config = load_runner_fleet_config(FLEET_CONFIG)
    assert config.declared_total("action") == 44
    reduced = [
        pool
        for host in config.hosts
        for pool in host.pools
        if pool.general_label_count is not None
    ]
    assert [(p.general_label_count, p.expected_count) for p in reduced] == [(4, 16)]


def test_a_negative_general_label_count_is_refused() -> None:
    row = {
        "runner_name_prefix": "example-ci-runner",
        "expected_count": 16,
        "classes": ("action",),
        "general_label_count": -1,
    }
    with pytest.raises(ValidationError, match="general_label_count"):
        ModelRunnerFleetPool.model_validate(row)


@pytest.mark.parametrize("size", [4, 16, 12])
def test_one_general_runner_missing_from_any_pool_still_fails(size: int) -> None:
    pools = _declared_action_pools()
    short = next(prefix for prefix, count in pools.items() if count == size)
    result = _run_canary(_multi_pool_payload({**pools, short: size - 1}))
    assert result.returncode != 0, result.stdout
    assert "missing=1 " in result.stdout, result.stdout


@pytest.mark.parametrize(
    ("extra", "lost"),
    [(1, {12: 1}), (12, {12: 12}), (1, {12: 1, 16: 1})],
)
def test_extra_labelled_runners_do_not_hide_runners_lost_from_other_pools(
    extra: int, lost: dict[int, int]
) -> None:
    """The count is per pool, and the shortfalls of all pools are added up."""
    pools = _declared_action_pools()
    registered = {
        prefix: count + extra if count == 4 else count - lost.get(count, 0)
        for prefix, count in pools.items()
    }
    result = _run_canary(_multi_pool_payload(registered))
    assert result.returncode != 0, result.stdout
    assert f"registered={sum(registered.values())} " in result.stdout, result.stdout
    assert f"missing={sum(lost.values())} " in result.stdout, result.stdout

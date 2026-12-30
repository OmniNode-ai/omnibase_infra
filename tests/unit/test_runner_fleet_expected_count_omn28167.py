# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fleet declaration expects only the runners that carry the general label (OMN-28167).

A pool may register more runners than it declares with the general label. The
fleet canary expects the label on the declared number only, so the others are
not reported as lost. Each case runs the real script against the real
declaration, with the harness of the canary's existing tests.
"""

from __future__ import annotations

import pytest

from tests.ci.test_runner_listener_liveness import (
    FLEET_CONFIG,
    _declared_action_pools,
    _multi_pool_payload,
    _run_canary,
)

pytestmark = pytest.mark.unit


def test_declaration_expects_32_general_runners_four_on_the_reduced_pool() -> None:
    pools = _declared_action_pools()
    assert sum(pools.values()) == 32, pools
    assert "general_label_count: 4" in FLEET_CONFIG.read_text(encoding="utf-8")
    assert sorted(pools.values()) == [0, 4, 12, 16]


def test_runners_without_the_label_on_purpose_are_not_posted_as_lost() -> None:
    """Each pool registers all its runners; only the declared number is labelled."""
    pools = _declared_action_pools()
    reduced = next((prefix for prefix, count in pools.items() if count == 4), None)
    assert reduced, f"no pool declares 4 general runners: {pools}"
    payload = _multi_pool_payload({**pools, reduced: 16})
    runners = payload["runners"]
    assert isinstance(runners, list)
    for runner in runners:
        prefix, _, number = runner["name"].rpartition("-")
        if prefix == reduced and int(number) > 4:
            runner["labels"] = [{"name": "self-hosted"}]
            runner["status"] = "offline" if number in {"9", "12"} else "online"
    result = _run_canary(payload)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "expected=32 registered=32" in result.stdout, result.stdout
    assert "missing=0" in result.stdout, result.stdout

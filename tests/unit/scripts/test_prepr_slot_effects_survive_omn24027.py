# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24027: a pre-PR slot's runtime-effects container survives its boot.

Measured on a pre-PR slot on 2026-12-13 (two runs, omnimarket#7709 composed over
the slot): the slot came up READY with a correct descriptor, then
``runtime-effects`` crash-looped until its ``on-failure:3`` restarts ran out, so
the pool read INCONCLUSIVE and tore the slot down. Two causes, both in the slot
render:

1. The consumer starts timed out on ``prepr1.onex.evt.omniclaude.*`` topics. The
   dev compose anchor turned the boot's topic warm off (OMN-22815), and the slot
   inherits it, so nothing created the slot-prefixed topics its subscribed
   contracts declare. The slot sets the switch back on: its broker namespace is
   empty at bring-up and teardown deletes every topic under the slot prefix.
2. ``too many connections for role_omniintelligence_prepr1``. The slot's own
   role (never the dev lane's) carried a budget of 6, but four slot containers
   each open an intelligence pool of up to five.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.unit.scripts import test_prepr_slot_restart_bound_omn21433 as restart_bound

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROVISIONER = REPO_ROOT / "scripts" / "provision_db_slot.sh"

SWITCH = "ONEX_BOOT_UNIVERSE_PROVISION"

# The slot containers that run the kernel and wire contracts that subscribe.
KERNEL_SERVICES = ("omninode-runtime", "runtime-effects", "runtime-worker")

# The role served 3 connections at the 2026-09-24 boot and refused at 6 on
# 2026-12-13 once runtime-effects wired the composed head. The runtime gives each
# handler pool up to 5 (ModelPostgresPoolConfig.from_dsn), so 6 held one pool and
# one connection. 14 holds two pools and the schema stamp, and is the most the
# declared server capacity admits beside the dev lane and both slots; the
# capacity test in test_db_slot_connection_budget.py holds that ceiling.
OLD_BUDGET = 6
MIN_BUDGET = 14


@pytest.fixture(scope="module")
def slot_render(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The slot's rendered services, from the restart-bound test's own render."""
    render = restart_bound.rendered_services
    rendered: dict[str, Any] = render.__wrapped__(tmp_path_factory)
    return rendered


@pytest.mark.parametrize("name", KERNEL_SERVICES)
def test_slot_kernel_boot_creates_the_topics_its_contracts_declare(
    name: str,
    slot_render: dict[str, Any],
) -> None:
    value = slot_render[name]["environment"].get(SWITCH)
    assert value == "1", (
        f"{name} renders {SWITCH}={value!r}: the slot's boot would create no "
        "topic beyond the contracts it already attached, so the "
        "prepr1.onex.evt.omniclaude.* topics runtime-effects subscribes to are "
        "never created and its consumer starts time out"
    )


def _limits() -> dict[str, int]:
    done = subprocess.run(
        ["bash", str(PROVISIONER), "--print-scope"],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "ONEX_DB_SLOT": "prepr1"},
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    limits: dict[str, int] = {}
    for line in done.stdout.splitlines():
        if line.startswith("connection_limit="):
            role, _, limit = line.split("=", 1)[1].partition(":")
            limits[role] = int(limit)
    return limits


def test_the_slot_intelligence_role_has_a_budget_past_the_one_that_refused() -> None:
    limits = _limits()
    assert "role_omniintelligence_prepr1" in limits, (
        "positive control: the slot has its own role_omniintelligence principal"
    )
    assert limits["role_omniintelligence_prepr1"] >= MIN_BUDGET, (
        f"{limits['role_omniintelligence_prepr1']} connections for "
        f"role_omniintelligence_prepr1; the {OLD_BUDGET} that refused "
        f"runtime-effects must reach {MIN_BUDGET}"
    )

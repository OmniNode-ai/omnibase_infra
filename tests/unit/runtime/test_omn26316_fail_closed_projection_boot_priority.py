# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26316: every projection that feeds a fail-closed reader attaches at boot.

The dev main boot split defers a contract the priority list does not name to its
first request. A projection that a fail-closed reader depends on then sits dormant
after a restart: the reader reads a stale watermark and refuses. projection_work_ledger
went dormant after the 02:54Z restart on 2026-12-09, work_ledger_rows max(projected_at)
stopped moving and 12 lanes were blocked at push and handoff.

The map below is spelled here, in this repository, so the check runs on every runner.
Add a projection to it when a new reader fails closed on its freshness.
projection_claude_hook_events is carried by the dev projection member, not the dev
runtime (OMN-19513), so it is not listed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.render_runtime_policy_env import load_contract, render_env

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "contracts" / "services" / "runtime_policy.contract.yaml"
ENV_FILE = ROOT / "docker" / "runtime-policy.env"

# projection contract -> the fail-closed reader that depends on its freshness
FAIL_CLOSED_PROJECTIONS: dict[str, str] = {
    "projection_work_ledger": "push and handoff ledger watermark check",
    "projection_hook_ledger": "hook ledger reader",
    "projection_overlay_store": "settings-store write reply",
}


@pytest.mark.parametrize("projection", sorted(FAIL_CLOSED_PROJECTIONS))
def test_dev_main_boot_priority_names_every_fail_closed_projection(
    projection: str,
) -> None:
    boot = load_contract(POLICY).profiles["dev"].processes["main"].boot
    assert boot is not None
    assert projection in boot.priority_contracts, FAIL_CLOSED_PROJECTIONS[projection]


def test_committed_env_carries_every_fail_closed_projection() -> None:
    rendered = render_env(load_contract(POLICY))[
        "DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS"
    ]
    committed = next(
        line.partition("=")[2]
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines()
        if line.startswith("DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS=")
    )
    assert committed == rendered
    assert set(FAIL_CLOSED_PROJECTIONS) <= set(committed.split(","))

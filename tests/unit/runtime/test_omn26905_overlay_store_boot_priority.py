# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26905: the dev main boot split attaches the overlay store projection at boot.

The lane overlay's boot_contracts carries projection_overlay_store, but the boot
subscription split deferred it to first request because the dev main boot priority
list did not name it. Measured on dev 2026-12-07: a settings-store write sent after
the 03:10Z restart woke the projection only at 03:28:48Z, after the setter's reply
window had closed, so the write got no answer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.event_bus.model_topic_readiness_config import (
    ModelTopicReadinessConfig,
)
from scripts.render_runtime_policy_env import load_contract, render_env
from tests.unit.runtime.auto_wiring.test_omn18087_boot_roster_and_priority import (
    _boot,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
POLICY = ROOT / "contracts" / "services" / "runtime_policy.contract.yaml"
ENV_FILE = ROOT / "docker" / "runtime-policy.env"

PROJECTION = "projection_overlay_store"
TOPIC = "onex.evt.omnimarket.overlay-store-loaded.v1"


def test_dev_main_boot_priority_names_the_overlay_store_projection() -> None:
    policy = load_contract(POLICY)
    boot = policy.profiles["dev"].processes["main"].boot
    assert boot is not None
    assert PROJECTION in boot.priority_contracts
    rendered = render_env(policy)["DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS"]
    assert PROJECTION in rendered.split(",")
    committed = next(
        line.partition("=")[2]
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines()
        if line.startswith("DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS=")
    )
    assert committed == rendered


@pytest.mark.asyncio
async def test_dev_main_boot_split_attaches_the_overlay_store_projection_at_boot() -> (
    None
):
    boot = load_contract(POLICY).profiles["dev"].processes["main"].boot
    assert boot is not None
    idle = tuple(
        (f"node_idle_{i:02d}", (f"onex.cmd.test.idle-{i}.v1",)) for i in range(5)
    )
    roster = (*idle, (PROJECTION, (TOPIC,)))

    bus, _manifest, exclusions, _results, _names = await _boot(
        roster,
        in_use=frozenset(),
        readiness_config=ModelTopicReadinessConfig(
            max_concurrent_contract_attach=boot.max_concurrent_contract_attach,
            priority_contracts=boot.priority_contracts,
        ),
    )

    assert {topic for topic, _ in bus.joins} == {TOPIC}
    assert PROJECTION not in {e.contract_name for e in exclusions}

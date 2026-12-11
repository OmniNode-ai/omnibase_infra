# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-24874: the dev main boot split attaches the two tenant read nodes at boot.

The h053 scenarios R8 and R9 ask node_tenant_savings_read_effect (R9's positive
control and R8's totals read) and node_tenant_delegations_read_effect (R8's runs
read) for a tenant read by bus command. The dev main boot priority list names
neither node, so the boot split defers them to first request and a command written
straight to the broker waits on a wake: the hourly R9 run recorded "no tenant read
terminal: TimeoutError" in 10 of 26 runs from 2026-12-08T13:00Z to
2026-12-09T13:00Z on h053, with the dormant-topic watch retry and the responder wait
of OMN-24874 already merged.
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

TENANT_READ_NODES = {
    "node_tenant_savings_read_effect": "onex.cmd.omnimarket.tenant-savings-read-requested.v1",
    "node_tenant_delegations_read_effect": "onex.cmd.omnimarket.tenant-delegations-read-requested.v1",
}


def test_dev_main_boot_priority_names_both_tenant_read_nodes() -> None:
    policy = load_contract(POLICY)
    boot = policy.profiles["dev"].processes["main"].boot
    assert boot is not None
    rendered = render_env(policy)["DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS"].split(",")
    for node in TENANT_READ_NODES:
        assert node in boot.priority_contracts
        assert node in rendered


@pytest.mark.asyncio
async def test_dev_main_boot_split_attaches_the_tenant_read_nodes_at_boot() -> None:
    boot = load_contract(POLICY).profiles["dev"].processes["main"].boot
    assert boot is not None
    idle = tuple(
        (f"node_idle_{i:02d}", (f"onex.cmd.test.idle-{i}.v1",)) for i in range(5)
    )
    roster = (*idle, *((node, (topic,)) for node, topic in TENANT_READ_NODES.items()))

    bus, _manifest, exclusions, _results, _names = await _boot(
        roster,
        in_use=frozenset(),
        readiness_config=ModelTopicReadinessConfig(
            max_concurrent_contract_attach=boot.max_concurrent_contract_attach,
            priority_contracts=boot.priority_contracts,
        ),
    )

    joined = {topic for topic, _ in bus.joins}
    assert joined == set(TENANT_READ_NODES.values())
    deferred = {e.contract_name for e in exclusions}
    assert deferred.isdisjoint(TENANT_READ_NODES)

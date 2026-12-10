# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26782: the dev main boot split attaches the two tenant nodes at boot.

Lane q-keyboot-0131c measured that overlay boot_contracts carries
node_tenant_api_key_effect but the boot subscription split defers it to first
request, because the dev main boot priority list names neither tenant node and a
client command on the broker never wakes a dormant node.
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

TENANT_NODES = {
    "node_tenant_provision_effect": "onex.cmd.omnimarket.tenant-provision-requested.v1",
    "node_tenant_api_key_effect": "onex.cmd.omnimarket.tenant-api-key-register-requested.v1",
}


def test_dev_main_boot_priority_names_both_tenant_nodes() -> None:
    policy = load_contract(POLICY)
    boot = policy.profiles["dev"].processes["main"].boot
    assert boot is not None
    rendered = render_env(policy)["DEV_RUNTIME_MAIN_BOOT_PRIORITY_CONTRACTS"].split(",")
    for node in TENANT_NODES:
        assert node in boot.priority_contracts
        assert node in rendered


@pytest.mark.asyncio
async def test_dev_main_boot_split_attaches_the_tenant_nodes_at_boot() -> None:
    boot = load_contract(POLICY).profiles["dev"].processes["main"].boot
    assert boot is not None
    idle = tuple(
        (f"node_idle_{i:02d}", (f"onex.cmd.test.idle-{i}.v1",)) for i in range(5)
    )
    roster = (*idle, *((node, (topic,)) for node, topic in TENANT_NODES.items()))

    bus, _manifest, exclusions, _results, _names = await _boot(
        roster,
        in_use=frozenset(),
        readiness_config=ModelTopicReadinessConfig(
            max_concurrent_contract_attach=boot.max_concurrent_contract_attach,
            priority_contracts=boot.priority_contracts,
        ),
    )

    joined = {topic for topic, _ in bus.joins}
    assert joined == set(TENANT_NODES.values())
    deferred = {e.contract_name for e in exclusions}
    assert deferred.isdisjoint(TENANT_NODES)

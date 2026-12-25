# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27111: a projection-only dev member subscribes no delegation orchestrator topic.

The members declared in ``config/dev_member_hosts.yaml`` (h051, h202) run the main
role with ``ONEX_RUNTIME_NODE_SELECTION`` naming projection nodes only. The kernel
registered the omnimarket delegation plugin regardless, so each member subscribed the
delegation orchestrator in its own consumer group with no handler and sent every
delegation event to the dead-letter topic.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from omnibase_infra.models.runtime.model_runtime_node_selection import (
    ENV_RUNTIME_NODE_SELECTION,
    ModelRuntimeNodeSelection,
)
from omnibase_infra.runtime.protocol_domain_plugin import RegistryDomainPlugin
from omnibase_infra.runtime.service_kernel import bootstrap
from tests.unit.runtime.conftest import force_inmemory_runtime_config
from tests.unit.runtime.test_discover_from_entry_points import _FakePlugin

pytestmark = pytest.mark.unit

SPEC = Path(__file__).resolve().parents[3] / "config" / "dev_member_hosts.yaml"


def _members() -> list[dict[str, Any]]:
    loaded = yaml.safe_load(SPEC.read_text("utf-8"))
    return list(loaded["members"])


@pytest.fixture(autouse=True)
def _omnimarket_active(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase_infra,omnimarket")


@pytest.mark.parametrize("member", _members(), ids=lambda m: str(m["host"]))
def test_projection_member_subscribes_no_delegation(
    member: dict[str, Any],
) -> None:
    selection = ModelRuntimeNodeSelection.from_env(
        {ENV_RUNTIME_NODE_SELECTION: ",".join(member["nodes"])}
    )
    assert selection.is_active
    assert selection.admits_delegation_plugin() is False


def test_unselected_main_runtime_still_registers_delegation() -> None:
    assert ModelRuntimeNodeSelection.from_env({}).admits_delegation_plugin()


def test_a_selection_naming_the_orchestrator_registers_delegation() -> None:
    selection = ModelRuntimeNodeSelection.from_env(
        {ENV_RUNTIME_NODE_SELECTION: "node_delegation_orchestrator"}
    )
    assert selection.admits_delegation_plugin()


def test_inactive_omnimarket_package_registers_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ONEX_ACTIVE_RUNTIME_PACKAGES", "omnibase_infra")
    assert not ModelRuntimeNodeSelection.from_env({}).admits_delegation_plugin()


class _IdleDelegationPlugin(_FakePlugin):
    def __init__(self) -> None:
        super().__init__("delegation")

    def should_activate(self, config: object) -> bool:
        return False


async def _boot_and_read_plugin_ids() -> list[str]:
    """Run the real ``bootstrap()`` over a fake delegation entry point."""
    entry_point = MagicMock(
        value="omnimarket.nodes.node_delegation_orchestrator.plugin:PluginDelegation"
    )
    entry_point.name = "delegation"
    entry_point.dist.name = "omnimarket"
    entry_point.load.return_value = _IdleDelegationPlugin
    installed = metadata.entry_points

    def entry_points(**params: str) -> Any:
        if params.get("group") == "onex.domain_plugins":
            return [entry_point]
        return installed(**params)

    registries: list[RegistryDomainPlugin] = []

    class _RecordingRegistry(RegistryDomainPlugin):
        def __init__(self) -> None:
            super().__init__()
            registries.append(self)

    host = MagicMock(input_topic="requests", output_topic="responses")
    host.start = AsyncMock()
    host.stop = AsyncMock()
    health = MagicMock(is_running=True)
    health.start = AsyncMock()
    health.stop = AsyncMock()
    kernel = "omnibase_infra.runtime.service_kernel"
    with (
        patch("importlib.metadata.entry_points", entry_points),
        patch(
            "omnibase_infra.runtime.protocol_domain_plugin.entry_points", entry_points
        ),
        patch(f"{kernel}.RegistryDomainPlugin", _RecordingRegistry),
        patch(f"{kernel}.RuntimeHostProcess", return_value=host),
        patch(
            "omnibase_infra.services.health_checker.ServiceHealth", return_value=health
        ),
        patch(f"{kernel}.asyncio.Event") as event,
    ):
        event.return_value.wait = AsyncMock(return_value=None)
        assert await bootstrap() == 0

    (registry,) = registries
    return [plugin.plugin_id for plugin in registry.get_all()]


@pytest.mark.parametrize(
    ("selected", "registered"),
    [
        (",".join(_members()[0]["nodes"]), False),
        ("node_delegation_orchestrator", True),
    ],
    ids=["omits-orchestrator", "names-orchestrator"],
)
async def test_boot_discovery_honours_the_delegation_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    selected: str,
    registered: bool,
) -> None:
    """OMN-28364: entry point discovery does not undo the kernel's skip."""
    force_inmemory_runtime_config(monkeypatch, tmp_path)
    monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)
    monkeypatch.setenv(ENV_RUNTIME_NODE_SELECTION, selected)

    assert ("delegation" in await _boot_and_read_plugin_ids()) is registered

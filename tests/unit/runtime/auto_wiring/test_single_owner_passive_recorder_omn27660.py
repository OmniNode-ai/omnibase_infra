# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A passive recorder is not an owner of a command topic (OMN-27660)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_core.errors.model_onex_error import ModelOnexError
from omnibase_infra.runtime.auto_wiring import handler_wiring as wiring
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)

pytestmark = pytest.mark.unit

TOPIC = "onex.cmd.omnibase-infra.delegation-request.v1"
LEDGER = (
    Path(wiring.__file__).resolve().parents[2]
    / "nodes"
    / "node_ledger_projection_compute"
    / "contract.yaml"
)


def _contract(name: str, *, passive: tuple[str, ...] = ()) -> ModelDiscoveredContract:
    return ModelDiscoveredContract(
        name=name,
        node_type="COMPUTE_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=Path(f"/nonexistent/{name}.yaml"),
        entry_point_name=name,
        package_name="pkg",
        event_bus=ModelEventBusWiring(
            subscribe_topics=(TOPIC,), passive_topics=passive
        ),
    )


def _manifest(*contracts: ModelDiscoveredContract) -> ModelAutoWiringManifest:
    return ModelAutoWiringManifest(contracts=contracts)


def test_passive_recorder_is_skipped_and_one_owner_is_named(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(wiring.ENV_SINGLE_OWNER_COMMAND_TOPICS, "1")
    manifest = _manifest(_contract("owner"), _contract("recorder", passive=(TOPIC,)))
    wiring._assert_single_owner_command_topics(manifest)
    assert "owned by" not in caplog.text


def test_two_real_owners_still_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(wiring.ENV_SINGLE_OWNER_COMMAND_TOPICS, "1")
    manifest = _manifest(_contract("one"), _contract("two"))
    with pytest.raises(ModelOnexError, match="owned by"):
        wiring._assert_single_owner_command_topics(manifest)


def test_ledger_projection_declares_its_command_topics_passive() -> None:
    import yaml

    bus = yaml.safe_load(LEDGER.read_text(encoding="utf-8"))["event_bus"]
    passive = set(bus["passive_topics"])
    assert TOPIC in passive
    assert passive <= set(bus["subscribe_topics"])
    # The commands DLQ topic has no ``cmd`` segment; the judge reads it as a command.
    assert all(
        ".cmd." in topic or topic == "onex.dlq.omnibase-infra.commands.v1"
        for topic in passive
    )

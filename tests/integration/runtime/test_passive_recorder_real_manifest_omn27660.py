# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The real discovered manifest does not count the ledger recorder as an owner (OMN-27660)."""

from __future__ import annotations

import pytest

from omnibase_core.errors.model_onex_error import ModelOnexError
from omnibase_infra.runtime.auto_wiring import handler_wiring as wiring
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts

pytestmark = pytest.mark.integration

_LEDGER = "node_ledger_projection_compute"


@pytest.fixture(autouse=True)
def _fresh_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONEX_AUTOWIRING_DISCOVERY_CACHE", "0")
    monkeypatch.delenv("ONEX_ACTIVE_RUNTIME_PACKAGES", raising=False)
    monkeypatch.setenv(wiring.ENV_SINGLE_OWNER_COMMAND_TOPICS, "1")


def test_real_ledger_contract_is_passive_and_not_named_as_owner() -> None:
    manifest = discover_contracts()
    ledger = next(c for c in manifest.contracts if c.name == _LEDGER)
    assert ledger.event_bus is not None
    passive = set(ledger.event_bus.passive_topics)
    assert passive
    assert passive <= set(ledger.event_bus.subscribe_topics)

    try:
        wiring._assert_single_owner_command_topics(manifest)
    except ModelOnexError as exc:
        message = str(exc)
        for topic in passive:
            assert topic not in message

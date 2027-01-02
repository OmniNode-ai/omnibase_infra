# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The boot owner judge names neither build-loop-append nor the commands DLQ (OMN-27660).

The ledger projection records both topics; node_build_loop_write_effect and
node_dlq_replay_effect own them. Over the real discovered contracts the judge
must therefore not list either topic as having two owners.
"""

from __future__ import annotations

import pytest

from omnibase_core.errors.model_onex_error import ModelOnexError
from omnibase_infra.runtime.auto_wiring import handler_wiring as wiring
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts

pytestmark = pytest.mark.integration

_LEDGER = "node_ledger_projection_compute"
_RECORDED = {
    "onex.cmd.omnibase-infra.build-loop-append.v1": "node_build_loop_write_effect",
    "onex.dlq.omnibase-infra.commands.v1": "node_dlq_replay_effect",
}


@pytest.fixture(autouse=True)
def _fresh_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ONEX_AUTOWIRING_DISCOVERY_CACHE", "0")
    monkeypatch.delenv("ONEX_ACTIVE_RUNTIME_PACKAGES", raising=False)
    monkeypatch.setenv(wiring.ENV_SINGLE_OWNER_COMMAND_TOPICS, "1")


@pytest.mark.parametrize(("topic", "owner"), sorted(_RECORDED.items()))
def test_ledger_records_topic_and_real_owner_still_owns_it(
    topic: str, owner: str
) -> None:
    manifest = discover_contracts()
    by_name = {c.name: c for c in manifest.contracts}
    ledger = by_name[_LEDGER].event_bus
    assert ledger is not None
    assert topic in ledger.subscribe_topics
    assert topic in ledger.passive_topics
    owner_bus = by_name[owner].event_bus
    assert owner_bus is not None
    assert topic in owner_bus.subscribe_topics
    assert topic not in owner_bus.passive_topics


def test_judge_does_not_name_the_recorded_topics() -> None:
    manifest = discover_contracts()
    message = ""
    try:
        wiring._assert_single_owner_command_topics(manifest)
    except ModelOnexError as exc:
        message = str(exc)
    for topic in _RECORDED:
        assert topic not in message

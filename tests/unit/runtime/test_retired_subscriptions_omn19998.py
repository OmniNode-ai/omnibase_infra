# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: subscriptions with no publisher are retired, not re-dated.

``node_ledger_projection_compute`` subscribed two topics whose only trace in the
publishing repositories is a topic enum and a wire schema:

* ``onex.evt.occ.nightly-promotion.v1`` - onex_change_control defines the topic
  (``GovernanceTopic.NIGHTLY_PROMOTION``) and its wire schema; its nightly
  promotion workflow holds no publish step.
* ``onex.evt.omnimarket.runtime-deployment-proof.v1`` - the topic string appears
  nowhere in omnimarket; ``node_redeploy_*`` contracts publish other topics.

The steel_onslaught terminal topic does have a publisher
(``KafkaTerminalEventForwarder``), so it is declared in the runtime topic
inventory instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_CONTRACT = (
    _ROOT / "src/omnibase_infra/nodes/node_ledger_projection_compute/contract.yaml"
)
_TOPICS = _ROOT / "src/omnibase_infra/runtime/topics.yaml"

_RETIRED = (
    "onex.evt.occ.nightly-promotion.v1",
    "onex.evt.omnimarket.runtime-deployment-proof.v1",
)
_STEEL = "onex.evt.steel-onslaught.match-terminal.v1"


def _contract() -> dict[str, Any]:
    loaded = yaml.safe_load(_CONTRACT.read_text())
    assert isinstance(loaded, dict)
    return loaded


def _subscribed() -> list[str]:
    return list(_contract()["event_bus"]["subscribe_topics"])


def _routed() -> list[str]:
    return [r["topic"] for r in _contract()["handler_routing"]["handlers"]]


@pytest.mark.parametrize("topic", _RETIRED)
def test_retired_topic_is_not_subscribed(topic: str) -> None:
    assert topic not in _subscribed()
    assert topic not in _routed()


def test_positive_control_a_live_topic_is_still_subscribed() -> None:
    assert _STEEL in _subscribed()
    assert _STEEL in _routed()


def test_steel_topic_is_declared_with_its_publisher() -> None:
    text = _TOPICS.read_text()
    declared = yaml.safe_load(text)["topics"]
    assert _STEEL in declared
    assert "KafkaTerminalEventForwarder" in text

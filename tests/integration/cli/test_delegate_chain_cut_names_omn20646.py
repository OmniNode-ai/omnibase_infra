# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-20646: from the delegate contracts to the chain check, with cut names.

The chain is resolved from contract files on disk, the group names come from
the event bus's own builder, and only the broker's admin client is faked.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
import yaml

from omnibase_infra.backends import backend_probe
from omnibase_infra.cli.delegate_locus import contract_downstream_chain
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka

pytestmark = pytest.mark.integration

_COMMAND = "synthetic.cmd.chain-request.v1"
_COMPLETED = "synthetic.evt.chain-completed.v1"
_SUBSCRIBE = [_COMMAND, "synthetic.evt.routing.v1", "synthetic.evt.inference-reply.v1"]
_BASE = "local.runtime_config-" + "node_delegation_orchestrator-" * 10 + "consume"


def _group(topic: str) -> str:
    return EventBusKafka()._resolve_effective_group_id(
        _BASE, topic, uuid4(), (topic, _BASE)
    )


def _chain_contracts(root: Path) -> Path:
    """Write the first-hop contract and the sibling that consumes its command."""
    contracts = {
        "node_first_hop": {
            "name": "node_first_hop",
            "delegation_runtime_dispatch": {
                "topics": {"command": _COMMAND, "completed": _COMPLETED}
            },
        },
        "node_chain": {
            "name": "node_chain",
            "event_bus": {
                "subscribe_topics": _SUBSCRIBE,
                "publish_topics": [_COMPLETED],
            },
        },
    }
    for name, body in contracts.items():
        (root / name).mkdir()
        (root / name / "contract.yaml").write_text(yaml.safe_dump(body))
    return root / "node_first_hop" / "contract.yaml"


@pytest.mark.parametrize(
    ("listed", "found"), [(_SUBSCRIBE, True), (_SUBSCRIBE[:-1], False)]
)
def test_chain_resolved_from_contracts_finds_cut_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    listed: list[str],
    found: bool,
) -> None:
    import aiokafka.admin

    groups = [_group(topic) for topic in listed]

    class _Admin:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def start(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def describe_cluster(self) -> dict[str, Any]:
            return {"brokers": [{"node_id": 1}]}

        async def _send_request(
            self, request: Any, node_id: int | None = None
        ) -> SimpleNamespace:
            return SimpleNamespace(
                error_code=0,
                groups=[(gid, "consumer", "Stable", {}) for gid in groups],
            )

        async def describe_consumer_groups(
            self, group_ids: list[str]
        ) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    groups=[(0, group_ids[0], "Stable", "consumer", "", [])]
                )
            ]

    monkeypatch.setattr(aiokafka.admin, "AIOKafkaAdminClient", _Admin)
    chain = contract_downstream_chain(_chain_contracts(tmp_path))
    assert chain is not None

    answer = backend_probe.live_chain_consumer_groups(
        command_topic=chain.command_topic,
        subscribe_topics=chain.subscribe_topics,
        bootstrap_servers="broker.invalid:19092",
    )

    assert answer == ((_group(_COMMAND),) if found else ())

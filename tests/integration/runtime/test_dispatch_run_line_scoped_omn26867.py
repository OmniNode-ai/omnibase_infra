# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26867: the run line is written on the production dispatch path.

A contract subscription callback calls ``dispatch_scoped`` with the dispatcher
ids its own wiring registered. This wires a real contract and its real handler
from disk and takes that path.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

import omnibase_infra
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.integration

_NODE = "node_ticket_contract_compose_effect"


async def test_contract_scoped_dispatch_writes_the_run_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    contract = (
        Path(omnibase_infra.__file__).parent / "nodes" / _NODE / "contract.yaml"
    ).resolve()
    engine = MessageDispatchEngine(logger=logging.getLogger("test.dispatch.scoped"))
    event_bus = MagicMock(spec=ProtocolEventBusLike)
    event_bus.subscribe = AsyncMock(return_value=AsyncMock())
    report = await wire_from_manifest(
        discover_contracts_from_paths([contract]),
        engine,
        event_bus=event_bus,
        environment="local",
    )
    assert report.total_failed == 0
    dispatcher_ids = report.results[0].dispatchers_registered
    engine.freeze()
    correlation_id = uuid4()

    with caplog.at_level(logging.INFO):
        await engine.dispatch_scoped(
            "onex.cmd.platform.ticket-contract-compose.v1",
            ModelEventEnvelope(
                payload={"ticket_ref": "OMN-99999999"},
                correlation_id=correlation_id,
                event_type="platform.ticket-contract-compose",
            ),
            allowed_dispatcher_ids=frozenset(dispatcher_ids),
        )

    lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Command dispatched:")
    ]
    assert len(lines) == 1, lines
    assert f"node={_NODE} correlation_id={correlation_id} " in lines[0]
    assert "package=omnibase_infra " in lines[0]
    assert "OMN-99999999" not in lines[0]

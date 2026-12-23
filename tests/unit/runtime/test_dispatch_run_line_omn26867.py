# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26867 AC26: one INFO run line per dispatched command.

Wires a real contract from disk with ``wire_from_manifest`` and the real handler,
then dispatches through the engine, so the node name and the handling package are
the ones auto-wiring records, not values the test hands to the log call.
"""

from __future__ import annotations

import logging
from importlib.metadata import version
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

import omnibase_infra
from omnibase_core.enums import EnumMessageCategory
from omnibase_core.models.dispatch.model_dispatch_route import ModelDispatchRoute
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.protocols import ProtocolEventBusLike
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.unit

_NODE = "node_ticket_contract_compose_effect"
_COMMAND_TOPIC = "onex.cmd.platform.ticket-contract-compose.v1"
_CONTRACT = (
    Path(omnibase_infra.__file__).parent / "nodes" / _NODE / "contract.yaml"
).resolve()
_PAYLOAD_MARKER = "OMN-99999999"
_LINE_PREFIX = "Command dispatched:"


async def _wired_engine() -> MessageDispatchEngine:
    manifest = discover_contracts_from_paths([_CONTRACT])
    assert [c.name for c in manifest.contracts] == [_NODE]
    engine = MessageDispatchEngine(logger=logging.getLogger("test.dispatch.run_line"))
    event_bus = MagicMock(spec=ProtocolEventBusLike)
    event_bus.subscribe = AsyncMock(return_value=AsyncMock())
    report = await wire_from_manifest(
        manifest, engine, event_bus=event_bus, environment="local"
    )
    assert report.total_failed == 0
    engine.freeze()
    return engine


def _run_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
        and record.getMessage().startswith(_LINE_PREFIX)
    ]


async def test_dispatched_command_writes_one_line_without_payload(
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = await _wired_engine()
    correlation_id = uuid4()
    envelope: ModelEventEnvelope[object] = ModelEventEnvelope(
        payload={"ticket_ref": _PAYLOAD_MARKER},
        correlation_id=correlation_id,
        event_type="platform.ticket-contract-compose",
    )

    with caplog.at_level(logging.INFO):
        result = await engine.dispatch(_COMMAND_TOPIC, envelope)

    assert result.dispatcher_id, result.error_message
    lines = _run_lines(caplog)
    assert len(lines) == 1, lines
    assert f"node={_NODE} " in lines[0]
    assert f"correlation_id={correlation_id} " in lines[0]
    assert "package=omnibase_infra " in lines[0]
    assert f"version={version('omnibase_infra')} " in lines[0]
    assert "revision=" in lines[0]
    assert _PAYLOAD_MARKER not in lines[0]


async def test_line_names_the_handler_package_not_the_wiring_package(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The dispatcher is a closure built here; the handler may live elsewhere."""
    manifest = discover_contracts_from_paths([_CONTRACT])
    contract = manifest.contracts[0]
    assert contract.handler_routing is not None
    entry = contract.handler_routing.handlers[0]
    foreign = entry.model_copy(
        update={
            "handler": entry.handler.model_copy(
                update={"module": "omnibase_spi.handler_elsewhere"}
            )
        }
    )
    routing = contract.handler_routing.model_copy(update={"handlers": (foreign,)})
    moved = manifest.model_copy(
        update={
            "contracts": (contract.model_copy(update={"handler_routing": routing}),)
        }
    )

    class _Handler:
        async def handle(self, envelope: object) -> None:
            return None

    engine = MessageDispatchEngine(logger=logging.getLogger("test.dispatch.run_line"))
    event_bus = MagicMock(spec=ProtocolEventBusLike)
    event_bus.subscribe = AsyncMock(return_value=AsyncMock())
    with patch(
        "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
        return_value=_Handler,
    ):
        report = await wire_from_manifest(
            moved, engine, event_bus=event_bus, environment="local"
        )
    assert report.total_failed == 0
    engine.freeze()

    with caplog.at_level(logging.INFO):
        await engine.dispatch(
            _COMMAND_TOPIC,
            ModelEventEnvelope(
                payload={"ticket_ref": _PAYLOAD_MARKER},
                correlation_id=uuid4(),
                event_type="platform.ticket-contract-compose",
            ),
        )

    lines = _run_lines(caplog)
    assert len(lines) == 1, lines
    assert "package=omnibase_spi " in lines[0]
    assert f"version={version('omnibase_spi')} " in lines[0]


async def test_dispatched_event_writes_no_run_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An event must not add a line: events carry the runtime's log volume."""
    engine = MessageDispatchEngine(logger=logging.getLogger("test.dispatch.run_line"))

    async def _on_event(envelope: object) -> None:
        return None

    engine.register_dispatcher(
        dispatcher_id="events",
        dispatcher=_on_event,
        category=EnumMessageCategory.EVENT,
    )
    engine.register_route(
        ModelDispatchRoute(
            route_id="events-route",
            topic_pattern="*.user.events.*",
            message_category=EnumMessageCategory.EVENT,
            handler_id="events",
        )
    )
    engine.freeze()

    with caplog.at_level(logging.INFO):
        result = await engine.dispatch(
            "dev.user.events.v1",
            ModelEventEnvelope(payload={"a": 1}, correlation_id=uuid4()),
        )

    assert result.dispatcher_id == "events", result.error_message
    assert _run_lines(caplog) == []

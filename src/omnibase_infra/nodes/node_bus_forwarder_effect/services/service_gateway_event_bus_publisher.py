# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The forwarder's local publish onto the bus its container supplies (OMN-27600).

Ruling 2026-12-14T22:11:18Z: a cloud event goes onto the machine's own bus and
the node subscribed there answers it; the bus is supplied by dependency
injection. This adapter is the forwarder's ``ProtocolGatewayPublisher`` over
that ``ProtocolEventBus`` -- the in-memory bus by default, a hosted bus where
the runtime's overlay registers one. It constructs no bus and names no bus
class. ``publish`` returns only after the bus returned its receipt, which is
what the delivery node waits for before it commits the source record.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import cast
from uuid import UUID

from omnibase_core.container import ModelONEXContainer
from omnibase_core.protocols.event_bus.protocol_event_bus import ProtocolEventBus
from omnibase_core.protocols.event_bus.protocol_event_bus_headers import (
    ProtocolEventBusHeaders,
)
from omnibase_infra.event_bus.models import ModelEventHeaders
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_publish_receipt import (
    ModelGatewayPublishReceipt,
)

_SOURCE = "node_bus_forwarder_effect"


def _envelope_fields(value: bytes) -> tuple[str, UUID | None, UUID | None]:
    """The event type, envelope id and correlation id of an encoded envelope."""
    try:
        decoded: object = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "gateway.inbound", None, None
    if not isinstance(decoded, dict):
        return "gateway.inbound", None, None
    event_type = decoded.get("event_type")

    def _uuid(name: str) -> UUID | None:
        try:
            return UUID(str(decoded.get(name)))
        except ValueError:
            return None

    return (
        event_type if isinstance(event_type, str) and event_type else "gateway.inbound",
        _uuid("envelope_id"),
        _uuid("correlation_id"),
    )


class NodeGatewayEventBusPublisher:
    """``ProtocolGatewayPublisher`` onto a container-resolved ``ProtocolEventBus``."""

    def __init__(self, *, event_bus: ProtocolEventBus) -> None:
        self._bus = event_bus

    async def publish(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: object | None = None,
    ) -> ModelGatewayPublishReceipt | None:
        """Publish on the runtime's bus; return once the bus acknowledged it.

        ``headers`` (the source record's transport headers) are not carried:
        the bus headers are rebuilt from the envelope, whose ``envelope_id``
        becomes ``message_id`` so a subscriber keys on the same identity.

        An in-process bus has no broker coordinate, so no receipt is invented
        (the OMN-17201 contract for a publisher that cannot say where).
        """
        event_type, envelope_id, correlation_id = _envelope_fields(value)
        fields: dict[str, object] = {
            "timestamp": datetime.now(UTC),
            "source": _SOURCE,
            "event_type": event_type,
        }
        if envelope_id is not None:
            fields["message_id"] = envelope_id
        if correlation_id is not None:
            fields["correlation_id"] = correlation_id
        bus_headers = ModelEventHeaders.model_validate(fields)
        await self._bus.publish(
            topic, key, value, cast("ProtocolEventBusHeaders", bus_headers)
        )
        return None


async def resolve_gateway_local_bus(
    container: ModelONEXContainer,
) -> ProtocolEventBus:
    """The hosting runtime's ``ProtocolEventBus``, as its container registered it."""
    key: object = ProtocolEventBus
    bus = await container.get_service_async(cast("type[object]", key))
    return cast("ProtocolEventBus", bus)


__all__ = ["NodeGatewayEventBusPublisher", "resolve_gateway_local_bus"]

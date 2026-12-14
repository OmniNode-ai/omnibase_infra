# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The forwarder's local leg on the bus its container supplies (OMN-27600).

``local_bus: {source: container}`` means the machine's own event bus: the one the
hosting runtime registered for ``ProtocolEventBusPublisher`` and
``ProtocolEventBusSubscriber``, where the nodes that answer a cloud command are
subscribed. This class constructs no bus. It adds the publish side to
``NodeLaneMirrorBusSource``, which already turns a pushed bus into the
forwarder's pull surface.

A slow subscriber. The in-memory bus delivers inline, so ``publish`` returns only
after the subscribed node has handled the command, which for a model call can
outlast the delivery watchdog. The watchdog cancels the waiting loop, not the
work: the bus publish runs in its own task, and the redelivered record joins the
publish already in flight instead of running the command a second time.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import cast

from pydantic import ValidationError

from omnibase_core.container import ModelONEXContainer
from omnibase_core.protocols.event_bus.protocol_event_bus_headers import (
    ProtocolEventBusHeaders,
)
from omnibase_core.protocols.event_bus.protocol_event_bus_publisher import (
    ProtocolEventBusPublisher,
)
from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
    ProtocolEventBusSubscriber,
)
from omnibase_infra.event_bus.models import ModelEventHeaders
from omnibase_infra.handlers.kafka_publish_headers import headers_for_unheadered_publish
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_forwarder_config import (
    ModelGatewayForwarderConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_publish_receipt import (
    ModelGatewayPublishReceipt,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_lane_mirror_bus_source import (
    NodeLaneMirrorBusSource,
)

_PublishKey = tuple[str, bytes | None, bytes]


def event_headers(topic: str, value: bytes, raw: object) -> ModelEventHeaders:
    """Typed bus headers from a transport's raw map.

    A header the bus models is carried; one it does not model, or that does not
    parse, falls back to the identity in the body, the rule every unheadered
    publish already follows. A malformed header never fails the publish.
    """
    if isinstance(raw, ModelEventHeaders):
        return raw
    fields: dict[str, object] = headers_for_unheadered_publish(
        topic, value, environment="gateway-forwarder", minted_identity_topics={topic}
    ).model_dump(mode="json", exclude_none=True)
    if not isinstance(raw, Mapping):
        return ModelEventHeaders.model_validate(fields)
    carried: dict[str, object] = {
        name: content.decode("utf-8", "replace")
        for name, content in raw.items()
        if name in ModelEventHeaders.model_fields and isinstance(content, bytes)
    }
    try:
        return ModelEventHeaders.model_validate({**fields, **carried})
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_url=False):
            carried.pop(str(error["loc"][0]), None)
        return ModelEventHeaders.model_validate({**fields, **carried})


class NodeGatewayContainerBus(NodeLaneMirrorBusSource):
    """Pull and publish sides of one container-supplied event bus."""

    def __init__(
        self,
        *,
        publisher: ProtocolEventBusPublisher,
        subscriber: ProtocolEventBusSubscriber,
        topics: tuple[str, ...],
        node_identity: ModelNodeIdentity,
    ) -> None:
        super().__init__(
            event_bus=subscriber, topics=topics, node_identity=node_identity
        )
        self._publisher = publisher
        self._publishing: dict[_PublishKey, asyncio.Task[None]] = {}

    async def publish(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: object | None = None,
    ) -> ModelGatewayPublishReceipt | None:
        """Publish on the machine's bus and return once the bus has confirmed it."""
        record: _PublishKey = (topic, key, value)
        task = self._publishing.get(record)
        if task is None:
            task = asyncio.create_task(
                self._publisher.publish(
                    topic,
                    key,
                    value,
                    # The wire-typed headers every infra bus takes; the core
                    # protocol types two of their fields more narrowly.
                    cast(
                        "ProtocolEventBusHeaders",
                        event_headers(topic, value, headers),
                    ),
                ),
                name="gateway-local-bus-publish",
            )
            self._publishing[record] = task
        try:
            await asyncio.shield(task)
        finally:
            if task.done():
                self._publishing.pop(record, None)
        return None

    async def close(self) -> None:
        """Drop the subscriptions and any publish still waiting on a subscriber."""
        await super().close()
        publishing = list(self._publishing.values())
        self._publishing.clear()
        for task in publishing:
            task.cancel()
        await asyncio.gather(*publishing, return_exceptions=True)


async def resolve_gateway_container_bus(
    container: ModelONEXContainer, config: ModelGatewayForwarderConfig
) -> NodeGatewayContainerBus:
    """The local leg over the bus the hosting runtime registered; no fallback."""
    # The Protocols are the registry keys; the container never instantiates them.
    publisher = await container.get_service_async(
        cast("type[object]", ProtocolEventBusPublisher)
    )
    subscriber = await container.get_service_async(
        cast("type[object]", ProtocolEventBusSubscriber)
    )
    return NodeGatewayContainerBus(
        publisher=cast("ProtocolEventBusPublisher", publisher),
        subscriber=cast("ProtocolEventBusSubscriber", subscriber),
        topics=config.declared_outbound_topics,
        node_identity=ModelNodeIdentity(
            env=config.tenant_identity.tenant_slug,
            service="omnibase_infra",
            node_name="node_bus_forwarder_effect",
            version="v1",
        ),
    )


__all__ = ["NodeGatewayContainerBus", "event_headers", "resolve_gateway_container_bus"]

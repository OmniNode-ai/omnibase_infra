# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Inbound gateway source that pulls the machine's commands over HTTPS (OMN-27600).

One more ``ProtocolGatewayConsumer``: ``NodeGatewayDelivery`` polls it, checks the
tenant, publishes on the local bus, marks the envelope and commits, exactly as it
does for the Kafka inbound leg. This class owns only the transport and the cursor.

Delivery. A pulled batch stays pending until every record in it is committed;
only then is the batch's ``next_cursor`` stored, and the next request sends the
stored cursor, which is how the cloud learns the batch was received. A crash at
any earlier point leaves the old cursor, so the same records come again and the
durable envelope marker suppresses the ones already published. ``poll`` returns
pending records without removing them, so a record the loop neither committed nor
nacked is simply returned again.

The long poll runs as its own task. The loop's poll timeout is far shorter than
the cloud's wait, so a poll that times out leaves the request open and the next
poll collects it, instead of opening a request per poll.

Named ``Node*`` for the reason ``NodeLaneMirrorBusSource`` is: ``Service*`` is a
hard-fail shape under the OMN-14350 lifecycle-class ratchet.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from itertools import islice
from typing import cast

import httpx
from pydantic import ValidationError

from omnibase_core.container import ModelONEXContainer
from omnibase_core.enums.enum_injection_scope import EnumInjectionScope
from omnibase_core.models.runtime.model_transport_message import ModelTransportMessage
from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.gateway.client.gateway_token_minter import GatewayTokenMinter
from omnibase_infra.gateway.client.gateway_transport_httpx import (
    GatewayTransportHttpx,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_forwarder_config import (
    ModelGatewayForwarderConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_https_inbound_config import (
    ModelGatewayHttpsInboundConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_pull_batch import (
    ModelGatewayPullBatch,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_keeper import (
    NodeGatewayAttachKeeper,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_token_source import (
    build_attach_token_source,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    ProtocolGatewayConsumer,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_pull_cursor_adapter import (
    NodeGatewayPullCursor,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_topic_transform import (
    prefix_topic,
)
from omnibase_infra.protocols.protocol_gateway_transport import (
    ProtocolGatewayTransport,
)

PULLED_PARTITION = -1
"""Partition stamped on every pulled record; a pulled record has no broker coordinate."""

_MIN_EMPTY_PULL_SECONDS = 1.0
"""Floor on an empty answer, so a cloud that does not hold the wait is not spun on."""

# The Protocol is the registry key; the container never instantiates it.
_INBOUND_SOURCE = cast("type[object]", ProtocolGatewayConsumer)

_REASON = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _refusal_reason(response: httpx.Response) -> str:
    """The route's own reason code, or ``unstated``; never any other response text."""
    try:
        body: object = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return "unstated"
    reason = body.get("error") if isinstance(body, dict) else None
    if isinstance(reason, str) and _REASON.fullmatch(reason):
        return reason
    return "unstated"


class NodeGatewayHttpsInboundSource:
    """``ProtocolGatewayConsumer`` over the cloud's batch-pull route."""

    def __init__(
        self,
        *,
        config: ModelGatewayHttpsInboundConfig,
        tenant_slug: str,
        resolve_token: Callable[[], Awaitable[str | None]],
        cursor_store: NodeGatewayPullCursor,
        client_factory: Callable[[], httpx.AsyncClient],
        attach: NodeGatewayAttachKeeper,
    ) -> None:
        self._config = config
        self._tenant_slug = tenant_slug
        self._resolve_token = resolve_token
        self._cursor_store = cursor_store
        self._client_factory = client_factory
        self._client: httpx.AsyncClient | None = None
        self._attach = attach
        self._request: asyncio.Task[ModelGatewayPullBatch | None] | None = None
        self._pending: dict[int, ModelTransportMessage] = {}
        self._next_cursor = ""
        self._last_offset = -1

    async def start(self) -> None:
        """Open the client. The first request is made by the first poll."""
        if self._client is None:
            self._client = self._client_factory()
        await self._attach.start()

    async def close(self) -> None:
        """Drop the open request and the client; pending records stay uncommitted."""
        request, self._request = self._request, None
        if request is not None:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        self._pending.clear()
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()
        # Last: the machine stays attached for as long as it can still pull.
        await self._attach.close()

    async def poll(
        self,
        *,
        max_messages: int,
        timeout_ms: int,
    ) -> Sequence[ModelTransportMessage]:
        """Return pending records, pulling the next batch when there are none."""
        if not self._pending:
            if self._request is None:
                self._request = asyncio.create_task(
                    self._pull(), name="gateway-https-inbound-pull"
                )
            done, _ = await asyncio.wait({self._request}, timeout=timeout_ms / 1000)
            if not done:
                return ()
            request, self._request = self._request, None
            batch = request.result()
            if batch is None:
                return ()
            if not batch.records:
                # Only another machine's records lay between the two cursors.
                await self._cursor_store.save(batch.next_cursor)
                return ()
            self._admit(batch)
        return tuple(islice(self._pending.values(), max_messages))

    async def commit(self, message: object) -> None:
        """Confirm one record; the last one of a batch stores the batch's cursor."""
        offset = self._offset_of(message)
        if offset not in self._pending:
            return
        if len(self._pending) == 1:
            # Stored before the record stops being pending: if the store fails,
            # the record is delivered again rather than the cursor being lost.
            await self._cursor_store.save(self._next_cursor)
        del self._pending[offset]

    async def nack(self, message: object) -> None:
        """Nothing to undo: an uncommitted record is still pending."""
        self._offset_of(message)

    @staticmethod
    def _offset_of(message: object) -> int:
        if not isinstance(message, ModelTransportMessage):
            raise TypeError("an HTTPS inbound source settles only its own records")
        return message.offset

    def _admit(self, batch: ModelGatewayPullBatch) -> None:
        self._next_cursor = batch.next_cursor
        for record in batch.records:
            self._last_offset += 1
            offset = self._last_offset
            self._pending[offset] = ModelTransportMessage(
                topic=(
                    record.topic
                    if record.topic.startswith("tenant-")
                    else prefix_topic(self._tenant_slug, record.topic)
                ),
                partition=PULLED_PARTITION,
                offset=offset,
                key=record.key,
                value=record.value,
                headers=record.headers,
                ack_token=None,
            )

    async def _pull(self) -> ModelGatewayPullBatch | None:
        """One request. Every failure is retryable and leaves the cursor alone."""
        client = self._client
        if client is None:
            raise RuntimeError("the HTTPS inbound source is not started")
        loop = asyncio.get_running_loop()
        began = loop.time()
        # The cloud answers 403 runtime-not-in-tenant to a runtime it has no
        # attached session for, so a pull never goes out before the attach.
        if not await self._attach.wait_attached(self._config.request_timeout_seconds):
            raise InfraUnavailableError(
                "gateway session is not attached; the pull was not sent"
            )
        cursor = await self._cursor_store.load()
        # Resolved per pull: the bearer token expires, and a source that kept the
        # one it started with would answer 401 until the process restarted.
        token = await self._resolve_token()
        if not token:
            raise InfraUnavailableError(
                "gateway https pull credential did not resolve; the cursor is unchanged"
            )
        params: dict[str, str] = {
            "runtime_id": self._config.edge_instance,
            "max_records": str(self._config.max_batch_records),
            "wait": str(self._config.wait_seconds),
        }
        if cursor is not None:
            params["cursor"] = cursor
        try:
            response = await client.get(
                self._config.pull_url,
                params=params,
                headers={"authorization": f"Bearer {token}"},
                timeout=self._config.request_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise InfraUnavailableError(
                f"gateway https pull route unreachable: {type(exc).__name__}"
            ) from exc
        batch: ModelGatewayPullBatch | None = None
        if response.status_code == 200:
            batch = self._decode(response, cursor)
        elif response.status_code != 204:
            raise InfraUnavailableError(
                f"gateway https pull route answered {response.status_code} "
                f"({_refusal_reason(response)}); the cursor is unchanged"
            )
        if batch is None or (not batch.records and batch.next_cursor == cursor):
            early = _MIN_EMPTY_PULL_SECONDS - (loop.time() - began)
            await asyncio.sleep(max(early, 0.0))
        return batch

    @staticmethod
    def _decode(response: httpx.Response, cursor: str | None) -> ModelGatewayPullBatch:
        try:
            batch = ModelGatewayPullBatch.model_validate_json(response.content)
        except ValidationError as exc:
            # Name where and why, never the input: it is tenant content.
            faults = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in exc.errors(include_input=False, include_url=False)[:3]
            )
            raise InfraUnavailableError(
                f"gateway https pull answer breaks the wire contract ({faults}); "
                "the cursor is unchanged"
            ) from None
        if batch.records and batch.next_cursor == cursor:
            raise InfraUnavailableError(
                "gateway https pull answered records without advancing the cursor"
            )
        return batch


async def register_gateway_inbound_source(
    container: ModelONEXContainer, source: ProtocolGatewayConsumer
) -> None:
    """Supply the forwarder's inbound source through its container."""
    await container.service_registry.register_instance(
        interface=_INBOUND_SOURCE,
        instance=source,
        scope=EnumInjectionScope.GLOBAL,
        metadata={"description": "gateway forwarder inbound source"},
    )


async def resolve_gateway_inbound_source(
    container: ModelONEXContainer,
) -> ProtocolGatewayConsumer:
    """The inbound source this forwarder's container supplies; no fallback."""
    return cast(
        "ProtocolGatewayConsumer", await container.get_service_async(_INBOUND_SOURCE)
    )


async def register_gateway_https_inbound_source(
    container: ModelONEXContainer,
    config: ModelGatewayForwarderConfig,
    *,
    resolve_secret: Callable[[str], Awaitable[str | None]],
    client_factory: Callable[[], httpx.AsyncClient],
    gateway_transport: ProtocolGatewayTransport | None = None,
    now: Callable[[], datetime] = GatewayTokenMinter.utc_now,
) -> None:
    """Register the HTTPS source the resolved config declares.

    The credential is the machine credential the outbound leg's
    ``credential_ref`` names; the pull and the session routes take an attach token
    minted from it per call (OMN-27802). An unresolved one refuses to start: there
    is no unauthenticated pull and no Kafka fallback.
    """
    inbound = config.https_inbound
    ingest = config.https_ingest
    if inbound is None or ingest is None:
        raise ValueError("this forwarder config declares no https_inbound leg")
    if not await resolve_secret(ingest.credential_ref):
        raise ValueError(
            "gateway https inbound leg is declared but its credential reference "
            f"{ingest.credential_ref} did not resolve in the secret store"
        )
    token_source = build_attach_token_source(
        resolve_secret=resolve_secret,
        credential_ref=ingest.credential_ref,
        transport=gateway_transport
        or GatewayTransportHttpx(timeout_seconds=ingest.request_timeout_seconds),
        now=now,
    )
    identity = config.tenant_identity
    await register_gateway_inbound_source(
        container,
        NodeGatewayHttpsInboundSource(
            config=inbound,
            tenant_slug=identity.tenant_slug,
            resolve_token=token_source,
            cursor_store=NodeGatewayPullCursor(
                path=config.dedupe_store_path,
                scope=f"{inbound.pull_url}|{identity.tenant_id}|{inbound.edge_instance}",
            ),
            client_factory=client_factory,
            attach=NodeGatewayAttachKeeper(
                config=inbound,
                resolve_token=token_source,
                resolve_attach_token=token_source.mint_fresh,
                client_factory=client_factory,
            ),
        ),
    )


__all__ = [
    "PULLED_PARTITION",
    "NodeGatewayHttpsInboundSource",
    "register_gateway_https_inbound_source",
    "register_gateway_inbound_source",
    "resolve_gateway_inbound_source",
]

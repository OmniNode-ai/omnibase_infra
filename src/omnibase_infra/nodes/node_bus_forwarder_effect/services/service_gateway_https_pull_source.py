# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Inbound gateway source pulled over the cloud's HTTPS door (OMN-27600).

Ruling 2026-11-14T14:03:35Z: one forwarder on every edge, only the transport
differs; the customer side starts every connection and pulls from a cursor.
This class is that transport for the inbound leg. It satisfies the existing
``ProtocolGatewayConsumer`` pull surface, so ``NodeGatewayDelivery`` -- the
trust boundary, the durable marker and the local publish -- is unchanged.

Wire (shared with the door, do not change one side alone)::

    GET <pull_url>?runtime_id=..&cursor=..&max_records=..&wait=..
    authorization: Bearer <batch-ingest token>
    200 {"records": [{event_id, topic, key, headers, value}], "next_cursor"}
    204 when ``wait`` lapses with no record

``key`` and ``value`` are base64, ``headers`` maps names to text, as on
batch-ingest. The caller confirms a batch by sending its ``next_cursor`` on the
next call, so the stored cursor is the acknowledgement: it is written only when
``commit`` has been called for every record of the batch, which the delivery
node does only after the local publish returned. A crash before that leaves the
old cursor on disk and the door delivers the batch again; the envelope marker
suppresses the duplicate publish.

``event_id`` and topic normalization are the shared ingest contract's
(``omnibase_core.models.contracts.model_ingest_contract``, OMN-25543). A record
whose ``event_id`` does not match its bytes never reaches the delivery node.
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from typing import cast

import httpx

from omnibase_core.container import ModelONEXContainer
from omnibase_core.enums import EnumInjectionScope
from omnibase_core.models.contracts.model_ingest_contract import (
    canonical_topic,
    compute_event_id,
)
from omnibase_core.models.runtime.model_transport_message import ModelTransportMessage
from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_forwarder_config import (
    ModelGatewayForwarderConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_https_pull_config import (
    ModelGatewayHttpsPullConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.models.model_gateway_publish_receipt import (
    ModelGatewayPublishReceipt,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_delivery import (
    ProtocolGatewayConsumer,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_forwarder import (
    ProtocolGatewayPublisher,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_topic_transform import (
    prefix_topic,
)

logger = logging.getLogger(__name__)

HTTPS_PULL_PARTITION = -2
"""Partition stamped on every record pulled over HTTPS; no broker assigns it."""


@dataclass
class _Batch:
    next_cursor: str
    outstanding: set[int] = field(default_factory=set)


class NodeGatewayHttpsPullSource:
    """``ProtocolGatewayConsumer`` over the door's batch-pull route.

    Named ``Node*`` for the reason ``NodeLaneMirrorBusSource`` is: ``Service*``
    is a hard-fail shape under the OMN-14350 lifecycle-class ratchet. The
    buffer is created by ``start``; nothing is constructed in ``__init__``.
    """

    _buffer: deque[ModelTransportMessage]
    _offsets: Iterator[int]

    def __init__(
        self,
        *,
        config: ModelGatewayHttpsPullConfig,
        tenant_slug: str,
        client: httpx.AsyncClient,
        auth_token: str,
        dead_letter: ProtocolGatewayPublisher,
    ) -> None:
        if not auth_token:
            raise ValueError("an https pull source requires the batch-ingest token")
        self._config = config
        self._tenant_slug = tenant_slug
        self._client = client
        self._auth_token = auth_token
        self._dead_letter = dead_letter
        self._cursor: str | None = None
        self._batch: _Batch | None = None

    @property
    def cursor(self) -> str | None:
        """The stored cursor: the last batch whose every record was committed."""
        return self._cursor

    async def start(self) -> None:
        """Load the stored cursor; nothing is fetched until ``poll``."""
        path = self._config.cursor_path
        self._buffer = deque()
        self._offsets = count()
        self._batch = None
        self._cursor = None
        if path.is_file():
            stored = path.read_text(encoding="utf-8").strip()
            self._cursor = stored or None

    async def close(self) -> None:
        """Drop buffered records uncommitted; the stored cursor redelivers them.

        The source owns the HTTP client it was given and closes it here.
        """
        self._buffer.clear()
        self._batch = None
        await self._client.aclose()

    async def poll(
        self,
        *,
        max_messages: int,
        timeout_ms: int,
    ) -> Sequence[ModelTransportMessage]:
        """Return buffered records, else pull the next batch from the cursor."""
        if not self._buffer:
            # Records polled but never committed (a delivery that raised
            # without a nack) are re-read from the unchanged stored cursor.
            self._batch = None
            await self._pull(max_records=max_messages, wait_ms=timeout_ms)
        batch: list[ModelTransportMessage] = []
        while self._buffer and len(batch) < max_messages:
            batch.append(self._buffer.popleft())
        return tuple(batch)

    async def commit(self, message: object) -> None:
        """Advance the stored cursor once every record of the batch is committed."""
        offset = self._own_offset(message)
        batch = self._batch
        if batch is None or offset not in batch.outstanding:
            return
        batch.outstanding.discard(offset)
        if not batch.outstanding:
            self._store_cursor(batch.next_cursor)
            self._batch = None

    async def nack(self, message: object) -> None:
        """Return the record to the head of the buffer for redelivery."""
        self._own_offset(message)
        self._buffer.appendleft(cast("ModelTransportMessage", message))

    async def send(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: Mapping[str, bytes] | None = None,
    ) -> ModelGatewayPublishReceipt | None:
        """Dead-letter a quarantined record through the configured publisher.

        The delivery node quarantines a refused record by calling ``send`` on
        its source and commits past it only when that returns. With no
        publisher failure the call raises, so the cursor is retained, never
        skipped.
        """
        return await self._dead_letter.publish(topic, key, value, headers)

    @staticmethod
    def _own_offset(message: object) -> int:
        if (
            not isinstance(message, ModelTransportMessage)
            or message.partition != HTTPS_PULL_PARTITION
        ):
            raise TypeError("an https pull source acknowledges only its own records")
        return message.offset

    def _store_cursor(self, cursor: str) -> None:
        path = self._config.cursor_path
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(f"{path.name}.tmp")
        with staged.open("w", encoding="utf-8") as handle:
            handle.write(cursor)
            handle.flush()
            os.fsync(handle.fileno())
        staged.replace(path)
        self._cursor = cursor

    async def _pull(self, *, max_records: int, wait_ms: int) -> None:
        params: dict[str, str] = {
            "runtime_id": self._config.runtime_id,
            "max_records": str(max_records),
            "wait": str(min(self._config.wait_seconds, wait_ms / 1000)),
        }
        if self._cursor is not None:
            params["cursor"] = self._cursor
        try:
            response = await self._client.get(
                self._config.pull_url,
                params=params,
                headers={"authorization": f"Bearer {self._auth_token}"},
                timeout=self._config.request_timeout_seconds
                + self._config.wait_seconds,
            )
        except httpx.HTTPError as exc:
            raise InfraUnavailableError(
                f"gateway https pull route unreachable: {type(exc).__name__}"
            ) from exc
        if response.status_code == 204:
            return
        if response.status_code >= 500:
            raise InfraUnavailableError(
                f"gateway https pull route returned {response.status_code}; "
                "retaining the stored cursor"
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"gateway https pull route refused the pull with status "
                f"{response.status_code}"
            )
        body: object = response.json()
        if not isinstance(body, dict):
            raise RuntimeError("gateway https pull answer is not a JSON object")
        next_cursor = body.get("next_cursor")
        records = body.get("records")
        if not isinstance(next_cursor, str) or not next_cursor:
            raise RuntimeError("gateway https pull answer carries no next_cursor")
        if not isinstance(records, list):
            raise RuntimeError("gateway https pull answer carries no records list")
        batch = _Batch(next_cursor=next_cursor)
        for record in records:
            message = self._decode_record(record)
            if message is None:
                continue
            batch.outstanding.add(message.offset)
            self._buffer.append(message)
        self._batch = batch
        if not batch.outstanding:
            # Every record of the batch was refused before delivery.
            self._store_cursor(next_cursor)
            self._batch = None

    def _decode_record(self, record: object) -> ModelTransportMessage | None:
        """One wire record as the transport message the delivery node reads.

        The topic travels on as the tenant wire topic the existing inbound
        trust boundary validates: a canonical topic is prefixed with this
        forwarder's own slug, a prefixed one is passed unchanged so a foreign
        prefix is refused there by name.
        """
        if not isinstance(record, dict):
            logger.error("Gateway https pull record refused: not an object")
            return None
        event_id = record.get("event_id")
        topic = record.get("topic")
        try:
            if not isinstance(event_id, str) or not isinstance(topic, str):
                raise ValueError("record carries no event_id or topic")
            value = base64.b64decode(str(record.get("value", "")), validate=True)
            raw_key = record.get("key")
            key = (
                None
                if raw_key is None
                else base64.b64decode(str(raw_key), validate=True)
            )
            raw_headers = record.get("headers") or {}
            if not isinstance(raw_headers, dict) or not all(
                isinstance(name, str) and isinstance(text, str)
                for name, text in raw_headers.items()
            ):
                raise ValueError("record headers must map names to text")
            headers = {
                str(name): str(text).encode("utf-8")
                for name, text in raw_headers.items()
            }
            canonical = canonical_topic(topic)
            if compute_event_id(topic, key, value, headers) != event_id:
                raise ValueError("event_id does not match the record bytes")
        except (ValueError, binascii.Error) as exc:
            # A refusal verdict, not a fault: no traceback is wanted here.
            logger.warning(
                "Gateway https pull record refused event_id=%s topic=%s reason=%s",
                event_id,
                topic,
                type(exc).__name__ if not str(exc) else str(exc),
            )
            return None
        wire_topic = (
            topic if canonical != topic else prefix_topic(self._tenant_slug, topic)
        )
        return ModelTransportMessage(
            topic=wire_topic,
            partition=HTTPS_PULL_PARTITION,
            offset=next(self._offsets),
            key=key,
            value=value,
            headers=headers,
            ack_token=None,
        )


async def register_gateway_inbound_source(
    container: ModelONEXContainer,
    source: ProtocolGatewayConsumer,
) -> None:
    """Register the inbound source in the container under its protocol."""
    key: object = ProtocolGatewayConsumer
    await container.service_registry.register_instance(
        interface=cast("type[object]", key),
        instance=source,
        scope=EnumInjectionScope.GLOBAL,
    )


async def resolve_gateway_inbound_source(
    container: ModelONEXContainer,
) -> ProtocolGatewayConsumer:
    """The inbound source the container supplies, as its composition registered it."""
    key: object = ProtocolGatewayConsumer
    source = await container.get_service_async(cast("type[object]", key))
    return cast("ProtocolGatewayConsumer", source)


def select_gateway_inbound_source(
    config: ModelGatewayForwarderConfig,
    transports: Mapping[str, ProtocolGatewayConsumer],
    inbound_source: ProtocolGatewayConsumer | None,
) -> ProtocolGatewayConsumer:
    """The inbound leg the contract selected.

    ``https_pull`` selects a container-supplied source and no cloud Kafka
    transport exists to fall back to; without it the inbound leg is the
    ``cloud`` transport ``build_gateway_transports`` built, and a handed-in
    source is refused rather than ignored.
    """
    if config.https_pull is None:
        if inbound_source is not None:
            raise ValueError(
                "the contract selects the cloud-broker inbound leg, so an "
                "inbound source must not be handed in"
            )
        return transports["cloud"]
    if inbound_source is None:
        raise ValueError(
            "the contract selects https_pull, so the inbound source must be "
            "supplied by the container (resolve_gateway_inbound_source)"
        )
    if "cloud" in transports:
        raise ValueError("https_pull is selected but a cloud Kafka leg was built")
    return inbound_source


__all__ = [
    "HTTPS_PULL_PARTITION",
    "NodeGatewayHttpsPullSource",
    "register_gateway_inbound_source",
    "resolve_gateway_inbound_source",
    "select_gateway_inbound_source",
]

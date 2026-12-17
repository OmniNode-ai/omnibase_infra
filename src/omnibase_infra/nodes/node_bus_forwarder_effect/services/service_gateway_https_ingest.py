# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The gateway's single HTTPS ingest route as the forwarder's publish boundary.

Moved out of ``runtime/gateway_forwarder.py`` (OMN-27802): the bearer is now a
per-publish callable, and the runtime module only shrinks.

Named ``Node*`` for the reason ``NodeLaneMirrorBusSource`` is: ``Service*`` is a
hard-fail shape under the OMN-14350 lifecycle-class ratchet.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping

import httpx

from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.event_bus.models import ModelEventHeaders
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayHttpsIngestConfig,
    ModelGatewayPublishReceipt,
)


class NodeGatewayHttpsIngest:
    """Adapt the gateway's single HTTPS ingest route to the publish boundary.

    Sibling of ``TransportGatewayBus``: it satisfies the node's existing
    ``ProtocolGatewayPublisher`` structurally and introduces NO new protocol
    (the node already owns ``ProtocolGatewayPublisher`` and
    ``ProtocolGatewayConsumer``; OMN-12912's protocol-ownership gate refuses a
    duplicate surface). It is a transport adapter, not a bespoke client class.

    Delivery semantics deliberately match what the direct-MSK leg got for free
    from the broker: a transient failure raises ``InfraUnavailableError``, the
    forwarder's retryable class, so ``_publish_with_delivery_retry`` retains the
    source message and the delivery node never commits the source offset. A 4xx
    is the route REFUSING this record, which retrying cannot fix, so it is
    deliberately raised as a non-retryable class instead of spinning forever.
    """

    def __init__(
        self,
        *,
        config: ModelGatewayHttpsIngestConfig,
        tenant_slug: str,
        client: httpx.AsyncClient,
        resolve_token: Callable[[], Awaitable[str | None]],
    ) -> None:
        self._config = config
        self._tenant_slug = tenant_slug
        self._client = client
        self._resolve_token = resolve_token

    async def publish(
        self,
        topic: str,
        key: bytes | None,
        value: bytes,
        headers: object | None = None,
    ) -> ModelGatewayPublishReceipt | None:
        """Publish over the HTTPS ingest route.

        Returns ``None``: this route answers with an HTTP status, not a broker
        coordinate, and OMN-17201's contract is that a publisher which cannot
        report where the record landed says so rather than inventing one.
        """
        await self.publish_batch([(topic, key, value, headers)])
        return None

    async def publish_batch(
        self,
        records: list[tuple[str, bytes | None, bytes, object | None]],
    ) -> None:
        """POST one real record batch and acknowledge only its whole result."""
        if not records:
            return
        from omnibase_core.models.contracts.model_ingest_contract import (
            compute_event_id,
        )

        encoded_records: list[dict[str, object]] = []
        for topic, key, value, headers in records:
            encoded_headers = self._encode_headers(headers)
            record: dict[str, object] = {
                "topic": topic,
                "key": base64.b64encode(key).decode("ascii")
                if key is not None
                else None,
                "value": base64.b64encode(value).decode("ascii"),
                "event_id": compute_event_id(
                    topic,
                    key,
                    value,
                    {
                        name: text.encode("utf-8")
                        for name, text in encoded_headers.items()
                    },
                ),
                "envelope_id": self._envelope_id(value),
            }
            if encoded_headers:
                record["headers"] = encoded_headers
            encoded_records.append(record)
        batch_key = (
            str(encoded_records[0]["event_id"])
            if len(encoded_records) == 1
            else hashlib.sha256(
                ",".join(str(record["event_id"]) for record in encoded_records).encode(
                    "ascii"
                )
            ).hexdigest()
        )
        # Minted per publish: the attach token expires within 900 seconds.
        token = await self._resolve_token()
        if not token:
            raise InfraUnavailableError(
                "gateway https ingest credential did not resolve; nothing was sent"
            )
        try:
            response = await self._client.post(
                self._config.ingest_url,
                json={"records": encoded_records},
                headers={
                    "authorization": f"Bearer {token}",
                    "idempotency-key": batch_key,
                    "content-type": "application/json",
                },
                timeout=self._config.request_timeout_seconds,
            )
        except httpx.HTTPError as exc:
            raise InfraUnavailableError(
                "gateway https ingest route unreachable for topic "
                f"{topic}: {type(exc).__name__}"
            ) from exc
        if response.status_code >= 500:
            raise InfraUnavailableError(
                f"gateway https ingest route returned {response.status_code}; "
                "retaining the source batch"
            )
        if response.status_code >= 400:
            raise RuntimeError(
                "gateway https ingest route rejected the batch "
                f"with status {response.status_code}; retrying a rejection cannot "
                "succeed, so this is not raised as the retryable class"
            )
        # The route answers with an HTTP status, not a broker coordinate. A
        # publisher that cannot say where the record landed says so.
        return

    @staticmethod
    def _envelope_id(value: bytes) -> str:
        try:
            decoded: object = json.loads(value.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "gateway https ingest requires a JSON envelope_id"
            ) from exc
        envelope_id = decoded.get("envelope_id") if isinstance(decoded, dict) else None
        if not isinstance(envelope_id, str) or not envelope_id.strip():
            raise ValueError(
                "gateway https ingest record carries no envelope_id; the standard "
                "envelope coordinate is required for traceability"
            )
        return envelope_id.strip()

    @staticmethod
    def _encode_headers(headers: object | None) -> dict[str, str]:
        if headers is None:
            return {}
        if isinstance(headers, ModelEventHeaders):
            return {
                header_key: str(header_value)
                for header_key, header_value in headers.model_dump(
                    mode="json", exclude_none=True
                ).items()
            }
        if isinstance(headers, Mapping):
            encoded: dict[str, str] = {}
            for header_key, header_value in headers.items():
                if not isinstance(header_key, str):
                    raise TypeError(
                        "gateway transport headers must map string keys to bytes"
                    )
                if isinstance(header_value, bytes):
                    encoded[header_key] = header_value.decode("utf-8", "replace")
                else:
                    raise TypeError(
                        "gateway transport headers must map string keys to bytes"
                    )
            return encoded
        raise TypeError("gateway transport headers must map string keys to bytes")


__all__ = ["NodeGatewayHttpsIngest"]

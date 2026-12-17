# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27802: the outbound HTTPS leg takes its bearer from the token source per publish."""

from __future__ import annotations

import json
from itertools import count
from uuid import uuid4

import httpx
import pytest

from omnibase_infra.runtime import gateway_forwarder
from tests.unit.nodes.node_bus_forwarder_effect.test_https_ingest_omn16459 import (
    INGEST_AUTH_REF,
    _https_ingest_config,
    _runtime_config,
)

pytestmark = pytest.mark.unit


async def test_outbound_token_per_publish() -> None:
    """Two publishes carry two bearers; a value resolved once at start is not reused."""
    issued = count(1)
    seen: list[str] = []

    async def resolve_secret(reference: str) -> str | None:
        assert reference == INGEST_AUTH_REF
        return f"token-{next(issued)}"

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(202)

    publisher, client = await gateway_forwarder.select_outbound_publish_transport(
        _runtime_config(_https_ingest_config()),
        kafka_bus=None,
        resolve_secret=resolve_secret,
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    )
    assert client is not None
    value = json.dumps(
        {
            "envelope_id": str(uuid4()),
            "event_type": "omnibase.hook.tool-executed",
            "payload": {"hello": "world"},
        }
    ).encode("utf-8")
    try:
        await publisher.publish("edge-test-topic", b"k", value, {})
        await publisher.publish("edge-test-topic", b"k", value, {})
    finally:
        await client.aclose()

    assert len(seen) == 2
    assert seen[0] != seen[1]
    assert seen[1] != "Bearer token-1"


async def test_outbound_token_refused_publish_sends_nothing() -> None:
    """A token source that stops resolving ends the publish; no request is sent."""
    tokens = iter(["token-1", None])
    sent: list[httpx.Request] = []

    async def resolve_secret(_reference: str) -> str | None:
        return next(tokens)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(202)

    publisher, client = await gateway_forwarder.select_outbound_publish_transport(
        _runtime_config(_https_ingest_config()),
        kafka_bus=None,
        resolve_secret=resolve_secret,
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ),
    )
    assert client is not None
    value = json.dumps(
        {"envelope_id": str(uuid4()), "event_type": "x.y", "payload": {}}
    ).encode("utf-8")
    from omnibase_infra.errors import InfraUnavailableError

    try:
        with pytest.raises(InfraUnavailableError):
            await publisher.publish("edge-test-topic", b"k", value, {})
    finally:
        await client.aclose()
    assert sent == []

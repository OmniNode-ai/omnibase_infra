# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27802: the outbound leg built by the forwarder mints its bearer per publish."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.runtime import gateway_forwarder
from tests.helpers.gateway_attach_token import (
    ATTACH_TOKEN_TTL_SECONDS,
    credential_document,
    fake_realm,
)
from tests.helpers.gateway_https_edge import COMMAND_TOPIC, edge_config

pytestmark = pytest.mark.unit

_VALUE = json.dumps({"envelope_id": "11111111-1111-4111-8111-111111111111"}).encode()


async def _select(
    tmp_path: Path, *, answered: list[httpx.Request]
) -> tuple[object, object, object]:
    fake, clock = fake_realm()
    resolved: list[str] = []

    async def resolve_secret(reference: str) -> str | None:
        resolved.append(reference)
        return credential_document()

    def client() -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            answered.append(request)
            return httpx.Response(200, json={})

        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    config = edge_config(tmp_path)
    publisher, http_client = await gateway_forwarder.select_outbound_publish_transport(
        config,
        kafka_bus=None,
        resolve_secret=resolve_secret,
        client_factory=client,
        gateway_transport=fake,
        now=clock,
    )
    assert http_client is not None
    return publisher, fake, clock


async def test_outbound_token_per_publish(tmp_path: Path) -> None:
    answered: list[httpx.Request] = []
    publisher, fake, clock = await _select(tmp_path, answered=answered)

    await publisher.publish(COMMAND_TOPIC, b"k", _VALUE)  # type: ignore[attr-defined]
    clock.advance(ATTACH_TOKEN_TTL_SECONDS + 1)  # type: ignore[attr-defined]
    await publisher.publish(COMMAND_TOPIC, b"k", _VALUE + b" ")  # type: ignore[attr-defined]

    bearers = [r.headers["authorization"].removeprefix("Bearer ") for r in answered]
    assert len(bearers) == 2
    assert bearers[0] != bearers[1]
    assert bearers == list(fake.exchanged_tokens)  # type: ignore[attr-defined]


async def test_outbound_token_per_publish_refused_sends_nothing(
    tmp_path: Path,
) -> None:
    answered: list[httpx.Request] = []
    publisher, fake, clock = await _select(tmp_path, answered=answered)
    await publisher.publish(COMMAND_TOPIC, b"k", _VALUE)  # type: ignore[attr-defined]
    clock.advance(ATTACH_TOKEN_TTL_SECONDS + 1)  # type: ignore[attr-defined]
    fake.token_endpoint_status = 401  # type: ignore[attr-defined]

    with pytest.raises(InfraUnavailableError):
        await publisher.publish(COMMAND_TOPIC, b"k", _VALUE + b" ")  # type: ignore[attr-defined]

    assert len(answered) == 1

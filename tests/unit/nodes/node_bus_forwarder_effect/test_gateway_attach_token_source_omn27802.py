# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Attach-token source: caching, re-mint on expiry, and fail-closed refusals (OMN-27802).

The ``NodeGatewayAttachTokenSource`` resolves a ``ModelGatewayCredential``,
delegates to the gateway token minter, and returns a bearer string suitable
for the ``Authorization`` header on gateway attach requests.  Attach tokens
carry a 900 s life; the source caches the minted token and re-uses it until
the token enters a 30 s skew window, at which point a fresh token is minted.

Two refusal paths are exercised:

* credential does not resolve (``resolve_credential`` returns ``None``);
* the token endpoint refuses the mint (HTTP 401).

In both cases the source raises ``InfraUnavailableError`` and the error
message must never contain the client secret.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_keeper import (
    NodeGatewayAttachKeeper,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_token_source import (
    NodeGatewayAttachTokenSource,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
    NodeGatewayHttpsInboundSource,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_pull_cursor_adapter import (
    NodeGatewayPullCursor,
)
from tests.helpers.gateway_https_edge import TENANT_SLUG, FakeCloud, edge_config
from tests.unit.gateway.conftest import (
    CLIENT_ID,
    CLIENT_SECRET,
    GATEWAY_BASE_URL,
    TOKEN_ENDPOINT,
    FakeGatewayTransport,
)

pytestmark = pytest.mark.unit

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_TENANT_SLUG = "acme"
_EDGE_INSTANCE_ID = "test-edge"


def _credential_json() -> str:
    """The stored form: the credential model's fields as one JSON document."""
    return json.dumps(
        {
            "tenant_slug": _TENANT_SLUG,
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "token_endpoint": TOKEN_ENDPOINT,
            "base_url": GATEWAY_BASE_URL,
            "edge_instance_id": _EDGE_INSTANCE_ID,
        }
    )


def _make_transport() -> FakeGatewayTransport:
    return FakeGatewayTransport(
        token_endpoint=TOKEN_ENDPOINT,
        gateway_base_url=GATEWAY_BASE_URL,
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
    )


def _make_source(
    transport: FakeGatewayTransport,
    *,
    credential_json: str | None = _credential_json(),
) -> NodeGatewayAttachTokenSource:
    return NodeGatewayAttachTokenSource(
        resolve_credential=AsyncMock(return_value=credential_json),
        transport=transport,
        clock=lambda: transport.now,
    )


# ---------------------------------------------------------------------------
# test 1 -- re-mint after expiry, cache within life
# ---------------------------------------------------------------------------


async def test_attach_token_source_remints() -> None:
    """First call mints; same token is returned within its 900 s life;
    after 901 s a *different* token is returned and the first is never
    handed back again."""
    transport = _make_transport()
    source = _make_source(transport)

    # -- first call ----------------------------------------------------------
    first_token = await source()
    assert isinstance(first_token, str)
    assert len(first_token) > 0
    assert len(transport.issued_tokens) == 1

    # -- within life: same token, no extra mint -----------------------------
    # Advance by 600 s -- well inside the 900 s life and outside the 30 s
    # skew window.
    transport.now = transport.now + timedelta(seconds=600)
    cached_token = await source()
    assert cached_token == first_token
    # No additional grant request was made.
    assert len(transport.issued_tokens) == 1

    # -- after expiry: different token ---------------------------------------
    # Advance past the 900 s life (901 s from original mint).
    transport.now = transport.now + timedelta(seconds=301)  # 600 + 301 = 901
    second_token = await source()
    assert isinstance(second_token, str)
    assert second_token != first_token
    # A second grant was issued.
    assert len(transport.issued_tokens) == 2

    # The first (expired) token is never returned again.
    third_token = await source()
    assert third_token == second_token
    assert third_token != first_token


# ---------------------------------------------------------------------------
# test 2 -- credential missing
# ---------------------------------------------------------------------------


async def test_attach_token_source_refused_credential_missing() -> None:
    """When ``resolve_credential`` returns ``None`` the source raises
    ``InfraUnavailableError`` and the error message does not contain the
    client secret."""
    transport = _make_transport()
    source = _make_source(transport, credential_json=None)

    with pytest.raises(InfraUnavailableError) as exc_info:
        await source()

    message = str(exc_info.value)
    assert CLIENT_SECRET not in message
    assert CLIENT_SECRET not in repr(exc_info.value)
    # No token was ever requested from the endpoint.
    assert len(transport.issued_tokens) == 0


# ---------------------------------------------------------------------------
# test 3 -- mint refused (401)
# ---------------------------------------------------------------------------


async def test_attach_token_source_refused_mint() -> None:
    """When the token endpoint returns 401 the source raises
    ``InfraUnavailableError`` and the error message does not contain the
    client secret."""
    transport = _make_transport()
    transport.token_endpoint_status = 401
    source = _make_source(transport)

    with pytest.raises(InfraUnavailableError) as exc_info:
        await source()

    message = str(exc_info.value)
    assert CLIENT_SECRET not in message
    assert CLIENT_SECRET not in repr(exc_info.value)
    # The endpoint was contacted but refused.
    assert len(transport.form_requests) >= 1

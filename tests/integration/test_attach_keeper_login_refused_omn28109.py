# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28109: keeper re-attaches through AdapterInfisical after a 403 refusal."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from omnibase_infra.adapters._internal.adapter_infisical import AdapterInfisical
from omnibase_infra.adapters.models.model_infisical_config import (
    ModelInfisicalAdapterConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services import (
    service_gateway_attach_keeper as keeper_module,
)
from tests.helpers.gateway_https_edge import (
    ATTACH_PATH,
    PRINCIPAL_ID,
    RUNTIME_ID,
    TENANT_ID,
    TENANT_SLUG,
    edge_config,
)

pytestmark = pytest.mark.integration

_real_sleep = asyncio.sleep


def _attachment() -> dict[str, object]:
    now = datetime.now(UTC)
    ends = now + timedelta(hours=1)
    return {
        "session": {
            "session_id": str(uuid4()),
            "tenant_id": str(TENANT_ID),
            "tenant_slug": TENANT_SLUG,
            "principal_id": PRINCIPAL_ID,
            "keycloak_client_id": "client",
            "edge_instance_id": RUNTIME_ID,
            "status": "ACTIVE",
            "attached_at": now.isoformat(),
            "last_heartbeat_at": now.isoformat(),
            "expires_at": ends.isoformat(),
        },
        "heartbeat_interval_seconds": 30,
        "renewal": {
            "mode": "RE_ATTACH",
            "session_expires_at": ends.isoformat(),
            "renew_not_before": (ends - timedelta(minutes=10)).isoformat(),
            "renew_at": (ends - timedelta(minutes=10)).isoformat(),
            "margin_seconds": 120,
            "jitter_seconds": 0,
        },
    }


async def _route(request: httpx.Request) -> httpx.Response:
    await _real_sleep(0)
    if request.url.path == ATTACH_PATH:
        return httpx.Response(200, json=_attachment())
    return httpx.Response(200, json={})


async def test_login_refused_keeper_reads_not_attached_then_attaches_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from infisical_sdk.infisical_requests import APIError

    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    adapter = AdapterInfisical(
        ModelInfisicalAdapterConfig(
            host="https://infisical.example.com",
            client_id=SecretStr("test-client-id"),
            client_secret=SecretStr("test-client-secret"),
            project_id=uuid4(),
        )
    )
    mock_client = MagicMock()
    adapter._client = mock_client
    adapter._authenticated = True
    store = {"refusing": False}

    def _read(**_kwargs: object) -> object:
        if store["refusing"]:
            raise APIError(
                message="expired token",
                status_code=403,
                response={"message": "expired token"},
            )
        result = MagicMock()
        result.secretValue = "token-1"
        result.version = 1
        return result

    mock_client.secrets.get_secret_by_name.side_effect = _read
    # A refused read logs in on a new SDK client; hand out the same fake store.
    monkeypatch.setattr(
        "infisical_sdk.InfisicalSDKClient", lambda **_kwargs: mock_client
    )

    async def resolve() -> str | None:
        return adapter.get_secret("GATEWAY_TOKEN").value.get_secret_value()

    async def fake_sleep(seconds: float) -> None:
        await _real_sleep(0)

    monkeypatch.setattr(keeper_module.asyncio, "sleep", fake_sleep)
    keeper = keeper_module.NodeGatewayAttachKeeper(
        config=config.https_inbound,
        resolve_token=resolve,
        resolve_attach_token=resolve,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(_route)),
    )
    await keeper.start()
    try:
        assert await keeper.wait_attached(5)
        store["refusing"] = True
        deadline = asyncio.get_running_loop().time() + 5
        while await keeper.wait_attached(0.05):
            assert asyncio.get_running_loop().time() < deadline
            await _real_sleep(0.01)
        assert mock_client.auth.universal_auth.login.call_count >= 1
        store["refusing"] = False
        assert await keeper.wait_attached(5)
        assert keeper._task is not None and not keeper._task.done()
    finally:
        await keeper.close()

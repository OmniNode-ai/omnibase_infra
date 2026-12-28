# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28109: keeper stays up and re-attaches after login refusals."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from omnibase_infra.errors import InfraAuthenticationError, SecretResolutionError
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

pytestmark = pytest.mark.unit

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


@pytest.mark.parametrize(
    "error_type", [SecretResolutionError, InfraAuthenticationError]
)
async def test_login_refused_keeper_reads_not_attached_then_attaches_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    state = {"failing": False}

    async def resolve() -> str | None:
        if state["failing"]:
            raise error_type("login refused")
        return "token-1"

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
        state["failing"] = True
        deadline = asyncio.get_running_loop().time() + 5
        while await keeper.wait_attached(0.05):
            assert asyncio.get_running_loop().time() < deadline
            await _real_sleep(0.01)
        assert not await keeper.wait_attached(0.05)
        state["failing"] = False
        assert await keeper.wait_attached(5)
        assert keeper._task is not None and not keeper._task.done()
    finally:
        await keeper.close()


@pytest.mark.parametrize(
    "error_type", [SecretResolutionError, InfraAuthenticationError]
)
async def test_login_refused_keeper_close_does_not_raise_while_login_unreadable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error_type: type[Exception]
) -> None:
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    state = {"failing": False}

    async def resolve() -> str | None:
        if state["failing"]:
            raise error_type("login refused")
        return "token-1"

    keeper = keeper_module.NodeGatewayAttachKeeper(
        config=config.https_inbound,
        resolve_token=resolve,
        resolve_attach_token=resolve,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(_route)),
    )
    await keeper.start()
    assert await keeper.wait_attached(5)
    state["failing"] = True
    with caplog.at_level("WARNING"):
        await keeper.close()
    assert "gateway detach not confirmed" in caplog.text

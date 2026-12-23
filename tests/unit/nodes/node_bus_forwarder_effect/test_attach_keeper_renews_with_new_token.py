# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28210: the attach keeper attaches with a newly minted token and never spins.

The gateway stamps a session's end from the token's own ``exp`` and names a
renewal instant a margin before it. A keeper that attached again with its cached
token got a session ending with that same token, so the renewal instant was
already past and it attached at once, again and again.

The fake mint hands out 300 second tokens and the fake gateway renews 120 seconds
before the end. The keeper's clock is injected, and its sleeps move that clock.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.nodes.node_bus_forwarder_effect.services import (
    service_gateway_attach_keeper as keeper_module,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_token_source import (
    NodeGatewayAttachTokenSource,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
    register_gateway_https_inbound_source,
    resolve_gateway_inbound_source,
)
from tests.helpers.gateway_attach_token import START, Clock, resolve_document
from tests.helpers.gateway_https_edge import (
    ATTACH_PATH,
    HEARTBEAT_PATH,
    PRINCIPAL_ID,
    RUNTIME_ID,
    TENANT_ID,
    TENANT_SLUG,
    edge_config,
)
from tests.unit.gateway.conftest import (
    CLIENT_ID,
    CLIENT_SECRET,
    GATEWAY_BASE_URL,
    TOKEN_ENDPOINT,
    FakeGatewayTransport,
)

pytestmark = pytest.mark.unit

_TOKEN_TTL_SECONDS = 300
_MARGIN_SECONDS = 120
_WINDOW_SECONDS = 300
_HEARTBEAT_SECONDS = 30
# A keeper that spins never moves the clock; the gateway stops counting here.
_ATTACH_CAP = 12

_real_sleep = asyncio.sleep


class _Gateway:
    """Session routes whose session ends when the presented token does."""

    def __init__(
        self,
        clock: Callable[[], datetime],
        *,
        renew_at: Callable[[datetime], datetime] | None = None,
        after_attach: Callable[[], None] | None = None,
    ) -> None:
        self._clock = clock
        self._renew_at = renew_at
        self._after_attach = after_attach
        self._token_ends: dict[str, datetime] = {}
        self.calls: list[tuple[str, str]] = []
        self.done = asyncio.Event()

    def bearers(self, path: str) -> list[str]:
        return [bearer for called, bearer in self.calls if called == path]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._route))

    async def _route(self, request: httpx.Request) -> httpx.Response:
        await _real_sleep(0)
        path = request.url.path
        bearer = request.headers["authorization"].removeprefix("Bearer ")
        self.calls.append((path, bearer))
        if path != ATTACH_PATH:
            return httpx.Response(204 if request.method == "GET" else 200, json={})
        if len(self.bearers(ATTACH_PATH)) >= _ATTACH_CAP:
            self.done.set()
            await asyncio.Event().wait()
        now = self._clock()
        # A token is first presented the instant it is minted.
        ends = self._token_ends.setdefault(
            bearer, now + timedelta(seconds=_TOKEN_TTL_SECONDS)
        )
        renew_at = (
            self._renew_at(now)
            if self._renew_at is not None
            else ends - timedelta(seconds=_MARGIN_SECONDS)
        )
        if self._after_attach is not None:
            self._after_attach()
        return httpx.Response(200, json=_attachment(now, ends, renew_at))


def _attachment(now: datetime, ends: datetime, renew_at: datetime) -> dict[str, object]:
    return {
        "session": {
            "session_id": str(uuid4()),
            "tenant_id": str(TENANT_ID),
            "tenant_slug": TENANT_SLUG,
            "principal_id": PRINCIPAL_ID,
            "keycloak_client_id": CLIENT_ID,
            "edge_instance_id": RUNTIME_ID,
            "status": "ACTIVE",
            "attached_at": now.isoformat(),
            "last_heartbeat_at": now.isoformat(),
            "expires_at": ends.isoformat(),
        },
        "heartbeat_interval_seconds": _HEARTBEAT_SECONDS,
        "renewal": {
            "mode": "RE_ATTACH",
            "session_expires_at": ends.isoformat(),
            "renew_not_before": renew_at.isoformat(),
            "renew_at": renew_at.isoformat(),
            "margin_seconds": _MARGIN_SECONDS,
            "jitter_seconds": 0,
        },
    }


def _mint() -> tuple[FakeGatewayTransport, Clock]:
    fake = FakeGatewayTransport(
        token_endpoint=TOKEN_ENDPOINT,
        gateway_base_url=GATEWAY_BASE_URL,
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        token_ttl_seconds=_TOKEN_TTL_SECONDS,
    )
    fake.now = START
    return fake, Clock(fake)


def _sleep_on(
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    gateway: _Gateway,
    *,
    until_seconds: float,
) -> list[float]:
    """Make every sleep of the keeper move the injected clock instead of waiting."""
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        if (clock() - START).total_seconds() + seconds > until_seconds:
            gateway.done.set()
            await asyncio.Event().wait()
        slept.append(seconds)
        clock.advance(seconds)
        await _real_sleep(0)

    monkeypatch.setattr(keeper_module.asyncio, "sleep", sleep)
    return slept


async def _run_keeper(
    tmp_path: Path,
    gateway: _Gateway,
    fake: FakeGatewayTransport,
    clock: Clock,
) -> None:
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )
    keeper = keeper_module.NodeGatewayAttachKeeper(
        config=config.https_inbound,
        resolve_token=source,
        resolve_attach_token=source.mint_fresh,
        client_factory=gateway.client,
        clock=clock,
    )
    await keeper.start()
    try:
        await asyncio.wait_for(gateway.done.wait(), 10)
        assert await keeper.wait_attached(1)
    finally:
        await keeper.close()


async def test_attaches_at_most_twice_in_a_token_lifetime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, clock = _mint()
    gateway = _Gateway(clock)
    _sleep_on(monkeypatch, clock, gateway, until_seconds=_WINDOW_SECONDS)

    await _run_keeper(tmp_path, gateway, fake, clock)

    attaches = gateway.bearers(ATTACH_PATH)
    assert len(attaches) == 2
    assert attaches[0] != attaches[1]
    # Heartbeat and detach keep the cached token: the one the last attach minted.
    assert set(gateway.bearers(HEARTBEAT_PATH)) == set(attaches)
    assert gateway.calls[-1][1] == attaches[-1]
    assert fake.exchange_count == 2


@pytest.mark.parametrize("seconds_past", [0, 60])
async def test_past_renewal_instant_waits_the_growing_delay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds_past: int
) -> None:
    fake, clock = _mint()
    gateway = _Gateway(
        clock, renew_at=lambda now: now - timedelta(seconds=seconds_past)
    )
    slept = _sleep_on(monkeypatch, clock, gateway, until_seconds=100)

    await _run_keeper(tmp_path, gateway, fake, clock)

    assert slept == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert len(gateway.bearers(ATTACH_PATH)) == len(slept) + 1


async def test_registered_source_gives_the_keeper_a_new_token_to_attach(
    tmp_path: Path,
) -> None:
    """The production wiring: a re-attach carries a token the first did not."""
    fake, clock = _mint()
    # The registered keeper reads the machine's clock, so the renewal instant is
    # put far behind it and the re-attach follows after the first retry delay.
    # The mint's clock moves per attach: one instant yields one token string.
    gateway = _Gateway(
        clock,
        renew_at=lambda now: now - timedelta(days=3650),
        after_attach=lambda: clock.advance(1),
    )
    gateway_config = edge_config(tmp_path).forwarder
    container = ModelONEXContainer()
    await register_gateway_https_inbound_source(
        container,
        gateway_config,
        resolve_secret=lambda _ref: resolve_document(),
        client_factory=gateway.client,
        gateway_transport=fake,
        now=clock,
    )
    source = await resolve_gateway_inbound_source(container)
    await source.start()
    try:
        async with asyncio.timeout(20):
            while len(gateway.bearers(ATTACH_PATH)) < 2:
                await _real_sleep(0.05)
    finally:
        await source.close()

    first, second = gateway.bearers(ATTACH_PATH)[:2]
    assert first != second
    assert fake.exchange_count == 2

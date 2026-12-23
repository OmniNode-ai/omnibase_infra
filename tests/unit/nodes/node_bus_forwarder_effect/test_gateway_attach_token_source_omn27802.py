# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27802: the https legs take a freshly minted attach token on every call.

The gateway's attach token expires within 900 seconds. A leg that kept one stored
value lost its session and every pull at the first expiry. Here the token source
sits on a fake realm and a clock the test moves, so the second pull after the
first token's expiry is observed carrying a different token, and a refused mint is
observed sending nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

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
from tests.helpers.gateway_attach_token import (
    ATTACH_TOKEN_TTL_SECONDS,
    credential_document,
    fake_realm,
    resolve_document,
    resolve_nothing,
)
from tests.helpers.gateway_https_edge import FakeCloud, edge_config

pytestmark = pytest.mark.unit


async def test_attach_token_source_remints_after_expiry() -> None:
    fake, clock = fake_realm()
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )

    first = await source()
    clock.advance(100)
    assert await source() == first
    assert fake.exchange_count == 1

    clock.advance(ATTACH_TOKEN_TTL_SECONDS)
    second = await source()

    assert second is not None and second != first
    assert fake.exchange_count == 2


async def test_attach_token_source_remints_on_a_pull_after_expiry(
    tmp_path: Path,
) -> None:
    fake, clock = fake_realm()
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    sent: list[tuple[str, str]] = []
    first_seen: dict[str, float] = {}

    async def answer(request: httpx.Request) -> httpx.Response:
        bearer = request.headers["authorization"].removeprefix("Bearer ")
        first_seen.setdefault(bearer, clock().timestamp())
        if clock().timestamp() >= first_seen[bearer] + ATTACH_TOKEN_TTL_SECONDS:
            return httpx.Response(401, json={"error": "token-expired"})
        sent.append((request.url.path, bearer))
        return httpx.Response(
            200, json={"records": [], "next_cursor": str(len(sent) + 100)}
        )

    cloud = FakeCloud(answer=answer, require_attach=False)
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )
    inbound = NodeGatewayHttpsInboundSource(
        config=config.https_inbound,
        tenant_slug=config.tenant_identity.tenant_slug,
        resolve_token=source,
        cursor_store=NodeGatewayPullCursor(path=config.dedupe_store_path, scope="edge"),
        client_factory=cloud.client,
        attach=NodeGatewayAttachKeeper(
            config=config.https_inbound,
            resolve_token=source,
            resolve_attach_token=source.mint_fresh,
            client_factory=cloud.client,
        ),
    )
    await inbound.start()
    try:
        await inbound.poll(max_messages=1, timeout_ms=5_000)
        clock.advance(ATTACH_TOKEN_TTL_SECONDS + 1)
        await inbound.poll(max_messages=1, timeout_ms=5_000)
    finally:
        await inbound.close()

    pulls = [bearer for path, bearer in sent if path.endswith("/batch-pull")]
    assert len(pulls) == 2
    assert pulls[0] != pulls[1]
    assert pulls[1] == fake.exchanged_tokens[-1]


async def test_attach_token_source_refused_credential_unresolved() -> None:
    fake, clock = fake_realm()
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_nothing, transport=fake, now=clock
    )

    assert await source() is None
    assert fake.form_requests == []


async def test_attach_token_source_refused_mint() -> None:
    fake, clock = fake_realm()
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )
    assert await source() is not None
    clock.advance(ATTACH_TOKEN_TTL_SECONDS)
    fake.token_endpoint_status = 401

    assert await source() is None


async def test_attach_token_source_refused_malformed_credential() -> None:
    fake, clock = fake_realm()

    async def malformed() -> str | None:
        return credential_document().replace("client_id", "client_ident")

    source = NodeGatewayAttachTokenSource(
        resolve_credential=malformed, transport=fake, now=clock
    )

    assert await source() is None
    assert fake.form_requests == []


class _Attached:
    """An attach leg that already holds a session, so the pull reaches its token."""

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def wait_attached(self, _timeout: float) -> bool:
        return True


def _inbound(
    tmp_path: Path,
    source: NodeGatewayAttachTokenSource,
    cloud: FakeCloud,
    attach: object,
) -> tuple[NodeGatewayHttpsInboundSource, NodeGatewayPullCursor]:
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    cursor = NodeGatewayPullCursor(path=config.dedupe_store_path, scope="edge")
    return (
        NodeGatewayHttpsInboundSource(
            config=config.https_inbound,
            tenant_slug=config.tenant_identity.tenant_slug,
            resolve_token=source,
            cursor_store=cursor,
            client_factory=cloud.client,
            attach=cast("NodeGatewayAttachKeeper", attach),
        ),
        cursor,
    )


async def test_attach_token_source_refused_pull_raises_and_keeps_the_cursor(
    tmp_path: Path,
) -> None:
    fake, clock = fake_realm()
    fake.token_endpoint_status = 401
    cloud = FakeCloud(require_attach=False)
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )
    inbound, cursor = _inbound(tmp_path, source, cloud, _Attached())
    await cursor.save("7")
    await inbound.start()
    try:
        with pytest.raises(InfraUnavailableError, match="did not resolve"):
            await inbound.poll(max_messages=1, timeout_ms=5_000)
    finally:
        await inbound.close()

    assert cloud.pulls == []
    assert await cursor.load() == "7"


async def test_attach_token_source_refused_attach_and_heartbeat_send_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake, clock = fake_realm()
    fake.token_endpoint_status = 401
    cloud = FakeCloud(require_attach=False)
    source = NodeGatewayAttachTokenSource(
        resolve_credential=resolve_document, transport=fake, now=clock
    )
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    keeper = NodeGatewayAttachKeeper(
        config=config.https_inbound,
        resolve_token=source,
        resolve_attach_token=source.mint_fresh,
        client_factory=cloud.client,
    )
    await keeper.start()
    try:
        assert not await keeper.wait_attached(0.3)
    finally:
        await keeper.close()

    assert "gateway session credential did not resolve" in caplog.text
    assert cloud.attach_calls == []
    assert cloud.heartbeats == []

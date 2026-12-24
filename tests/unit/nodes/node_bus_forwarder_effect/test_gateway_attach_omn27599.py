# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27599: the HTTPS inbound source attaches, heartbeats and detaches.

The cloud admits a pull only for a runtime whose gateway session is attached for
the token's tenant. These tests drive the real ``NodeGatewayHttpsInboundSource``
against a fake cloud that enforces exactly that, so a forwarder that never
attaches answers 403 runtime-not-in-tenant, as measured on 2026-12-15.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_keeper import (
    NodeGatewayAttachKeeper,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
    NodeGatewayHttpsInboundSource,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_pull_cursor_adapter import (
    NodeGatewayPullCursor,
)
from tests.helpers.gateway_https_edge import (
    RUNTIME_ID,
    FakeCloud,
    command_record,
    edge_config,
    resolve_token,
)

pytestmark = pytest.mark.unit

_CONTRACT = (
    Path(__file__).parents[4]
    / "src/omnibase_infra/nodes/node_bus_forwarder_effect/contract.yaml"
)


def _source(tmp_path: Path, cloud: FakeCloud) -> NodeGatewayHttpsInboundSource:
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    return NodeGatewayHttpsInboundSource(
        config=config.https_inbound,
        tenant_slug=config.tenant_identity.tenant_slug,
        resolve_token=resolve_token,
        cursor_store=NodeGatewayPullCursor(path=config.dedupe_store_path, scope="edge"),
        client_factory=cloud.client,
        attach=NodeGatewayAttachKeeper(
            config=config.https_inbound,
            resolve_token=resolve_token,
            resolve_attach_token=resolve_token,
            client_factory=cloud.client,
        ),
    )


@pytest.mark.asyncio
async def test_gateway_attach_pull_answers_200_not_403(tmp_path: Path) -> None:
    _, record = command_record()
    cloud = FakeCloud(record)
    source = _source(tmp_path, cloud)
    await source.start()
    try:
        messages = await source.poll(max_messages=1, timeout_ms=5_000)
    finally:
        await source.close()

    assert cloud.attach_calls == [{"edge_instance_id": RUNTIME_ID}]
    assert len(messages) == 1
    assert cloud.pull_statuses == [200]


@pytest.mark.asyncio
async def test_gateway_attach_idle_pull_answers_204_not_403(tmp_path: Path) -> None:
    cloud = FakeCloud()
    source = _source(tmp_path, cloud)
    await source.start()
    try:
        assert await source.poll(max_messages=1, timeout_ms=5_000) == ()
    finally:
        await source.close()

    assert cloud.pull_statuses == [204]


@pytest.mark.asyncio
async def test_gateway_attach_heartbeats_while_the_forwarder_runs(
    tmp_path: Path,
) -> None:
    cloud = FakeCloud()
    source = _source(tmp_path, cloud)
    await source.start()
    try:
        await asyncio.sleep(2.5)
    finally:
        await source.close()

    assert len(cloud.heartbeats) >= 2
    assert set(cloud.heartbeats) == {str(cloud.session_id)}


@pytest.mark.asyncio
async def test_gateway_attach_lapses_when_the_forwarder_stops(tmp_path: Path) -> None:
    cloud = FakeCloud()
    source = _source(tmp_path, cloud)
    await source.start()
    await asyncio.sleep(1.2)
    assert cloud.attached_runtimes == {RUNTIME_ID}

    await source.close()
    beats = len(cloud.heartbeats)
    await asyncio.sleep(1.5)

    assert cloud.attached_runtimes == set()
    assert len(cloud.detaches) == 1
    assert len(cloud.heartbeats) == beats


@pytest.mark.asyncio
async def test_gateway_attach_attaches_again_after_the_session_is_lost(
    tmp_path: Path,
) -> None:
    cloud = FakeCloud()
    source = _source(tmp_path, cloud)
    await source.start()
    try:
        await asyncio.sleep(1.2)
        cloud.refuse_heartbeat = 404
        await asyncio.sleep(1.5)
        cloud.refuse_heartbeat = None
        await asyncio.sleep(1.5)
    finally:
        await source.close()

    assert len(cloud.attach_calls) >= 2
    assert cloud.heartbeats


def test_gateway_forwarder_sends_a_failed_model_call_to_the_cloud() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    outbound = contract["config"]["gateway_forwarder"]["mirror_topics"]["outbound"]

    assert "onex.evt.omnibase-infra.inference-response-failed.v1" in outbound
    assert "onex.evt.omnibase-infra.inference-response.v1" in outbound

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27599: a started forwarder source stays attached across a pull, then detaches.

Integration view of the attach keeper wired into the real HTTPS inbound source
(the way the forwarder wires it), against a fake cloud that answers 403 for any
runtime that is not attached.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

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

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_attached_forwarder_pulls_a_command_then_detaches(
    tmp_path: Path,
) -> None:
    _, record = command_record()
    cloud = FakeCloud(record)
    config = edge_config(tmp_path).forwarder
    assert config.https_inbound is not None
    source = NodeGatewayHttpsInboundSource(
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
    await source.start()
    try:
        messages = await source.poll(max_messages=1, timeout_ms=5_000)
        assert cloud.attached_runtimes == {RUNTIME_ID}
    finally:
        await source.close()
    await asyncio.sleep(0.2)

    assert len(messages) == 1
    assert cloud.pull_statuses == [200]
    assert cloud.attached_runtimes == set()
    assert len(cloud.detaches) == 1

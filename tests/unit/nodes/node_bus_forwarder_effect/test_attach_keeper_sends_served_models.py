# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28106 AC2: the forwarder tells the cloud which models this machine serves.

The list is read from the machine's own model endpoint, never from the cloud, and a
model the endpoint does not serve is never announced. The real loader, the real
HTTPS inbound source and the real attach keeper run against a fake cloud and a fake
model endpoint that share one HTTP transport.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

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
    edge_config,
    resolve_token,
)

pytestmark = pytest.mark.unit

ENDPOINT = "http://model-host.example.test:8000"


class CloudAndModelEndpoint(FakeCloud):
    """The fake cloud, plus this machine's own OpenAI-compatible model endpoint."""

    def __init__(self, *served: str, endpoint_status: int = 200) -> None:
        super().__init__()
        self.served = list(served)
        self.endpoint_status = endpoint_status
        self.endpoint_requests: list[httpx.Request] = []

    async def _route(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "model-host.example.test":
            return await super()._route(request)
        self.endpoint_requests.append(request)
        assert request.url.path == "/v1/models"
        return httpx.Response(
            self.endpoint_status,
            json={"object": "list", "data": [{"id": name} for name in self.served]},
        )


def _source(
    tmp_path: Path, cloud: FakeCloud, **forwarder: object
) -> NodeGatewayHttpsInboundSource:
    config = edge_config(tmp_path, **forwarder).forwarder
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


async def _run_for(source: NodeGatewayHttpsInboundSource, seconds: float) -> None:
    await source.start()
    try:
        await asyncio.sleep(seconds)
    finally:
        await source.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
async def test_attach_keeper_sends_served_models_the_endpoint_lists(
    tmp_path: Path, suffix: str
) -> None:
    cloud = CloudAndModelEndpoint("model-b", "model-a")
    await _run_for(_source(tmp_path, cloud, model_endpoint_url=ENDPOINT + suffix), 0.3)

    assert cloud.attach_calls == [
        {
            "edge_instance_id": RUNTIME_ID,
            "served_models": ["model-a", "model-b"],
        }
    ]
    # The cloud's bearer token is for the cloud only.
    assert all("authorization" not in r.headers for r in cloud.endpoint_requests)


@pytest.mark.asyncio
async def test_attach_keeper_sends_served_models_the_deployment_names_and_no_other(
    tmp_path: Path,
) -> None:
    cloud = CloudAndModelEndpoint("model-b", "private-finetune")
    await _run_for(
        _source(
            tmp_path,
            cloud,
            model_endpoint_url=ENDPOINT,
            served_models=["model-b"],
        ),
        0.3,
    )

    (call,) = cloud.attach_calls
    assert call["served_models"] == ["model-b"]


@pytest.mark.asyncio
async def test_attach_keeper_sends_served_models_never_one_the_endpoint_lacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cloud = CloudAndModelEndpoint("model-b")
    await _run_for(
        _source(
            tmp_path,
            cloud,
            model_endpoint_url=ENDPOINT,
            served_models=["model-b", "not-loaded"],
        ),
        0.3,
    )

    assert cloud.attach_calls == []
    assert "does not serve not-loaded" in caplog.text


@pytest.mark.asyncio
async def test_attach_keeper_sends_served_models_only_after_the_endpoint_answers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cloud = CloudAndModelEndpoint("model-b", endpoint_status=503)
    source = _source(tmp_path, cloud, model_endpoint_url=ENDPOINT)
    await source.start()
    try:
        await asyncio.sleep(0.3)
        assert cloud.attach_calls == []
        assert "model endpoint answered 503" in caplog.text
        cloud.endpoint_status = 200
        await asyncio.sleep(1.2)
    finally:
        await source.close()

    (call,) = cloud.attach_calls
    assert call["served_models"] == ["model-b"]


@pytest.mark.asyncio
async def test_attach_keeper_sends_served_models_key_only_with_an_endpoint(
    tmp_path: Path,
) -> None:
    cloud = CloudAndModelEndpoint("model-b")
    await _run_for(_source(tmp_path, cloud), 0.3)

    assert cloud.attach_calls == [{"edge_instance_id": RUNTIME_ID}]
    assert cloud.endpoint_requests == []


@pytest.mark.parametrize(
    ("forwarder", "message"),
    [
        ({"served_models": ["m"]}, "served_models needs model_endpoint_url"),
        ({"model_endpoint_url": "model-host:8000"}, "model_endpoint_url"),
        (
            {"model_endpoint_url": "http://user:secret@model-host:8000"},
            "must not carry a credential",
        ),
    ],
)
def test_attach_keeper_sends_served_models_refuses_an_unusable_setting(
    tmp_path: Path, forwarder: dict[str, object], message: str
) -> None:
    with pytest.raises((ValidationError, ValueError), match=message):
        edge_config(tmp_path, **forwarder)

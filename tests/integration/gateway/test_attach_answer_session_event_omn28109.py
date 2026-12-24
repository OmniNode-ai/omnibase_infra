# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28109: the real attach handler's answer is one the real keeper accepts.

The gateway attach handler produces the response (Keycloak is the only thing
faked), and the forwarder's attach keeper reads that response's own JSON.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_keeper import (
    NodeGatewayAttachKeeper,
)
from omnibase_infra.nodes.node_gateway_attach_effect.handlers.handler_gateway_attach import (
    HandlerGatewayAttach,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_config import (
    ModelGatewayAttachConfig,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_request import (
    ModelGatewayAttachRequest,
)
from omnibase_infra.nodes.node_gateway_attach_effect.services.store_gateway_session_memory import (
    StoreGatewaySessionMemory,
)
from tests.helpers.gateway_https_edge import edge_config, resolve_token
from tests.unit.nodes.node_gateway_attach_effect._jwt_test_support import (
    TENANT_KID,
    generate_key_material,
    jwks_response_body,
    sign_claims,
)
from tests.unit.nodes.node_gateway_attach_effect.test_handlers import (
    ISSUER,
    _claims,
    _FakeResponse,
    _FakeSecretResolver,
    _introspection_active,
    _patch_client,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_keeper_accepts_the_answer_the_attach_handler_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Held before the handler's Keycloak fake replaces httpx.AsyncClient.
    real_client = httpx.AsyncClient
    key = generate_key_material(TENANT_KID)
    _patch_client(
        monkeypatch,
        get_result=_FakeResponse(200, jwks_response_body(key)),
        post_result=_introspection_active(),
    )
    config = ModelGatewayAttachConfig()
    handler = HandlerGatewayAttach(
        config=config,
        session_store=StoreGatewaySessionMemory(),
        secret_resolver=cast(
            "Any",
            _FakeSecretResolver(
                {
                    config.keycloak_issuer_ref: ISSUER,
                    config.keycloak_introspection_ref: "https://keycloak.invalid/introspect",
                    config.keycloak_jwks_ref: "https://keycloak.invalid/jwks",
                    f"{config.keycloak_admin_client_ref}.client_id": "admin-cli",
                    f"{config.keycloak_admin_client_ref}.client_secret": "unused",
                }
            ),
        ),
    )
    answer = await handler.handle(
        ModelGatewayAttachRequest(
            access_token=sign_claims(key, _claims()), edge_instance_id="edge-a"
        )
    )
    forwarder = edge_config(tmp_path).forwarder
    assert forwarder.https_inbound is not None
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, content=answer.model_dump_json())
    )
    keeper = NodeGatewayAttachKeeper(
        config=forwarder.https_inbound,
        resolve_token=resolve_token,
        resolve_attach_token=resolve_token,
        client_factory=lambda: real_client(transport=transport),
    )

    await keeper.start()
    try:
        assert await keeper.wait_attached(timeout=5)
    finally:
        await keeper.close()

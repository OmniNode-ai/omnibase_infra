# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27548 AC2: the kernel's boot step makes a machine route work for one user only.

The unit tests build the handler's container by hand. This one registers the
session store and the clock through ``register_machine_route_services`` -- the
call ``plan_runtime_deferral`` makes -- and then routes through the handler that
container yields: a call from machine A reaches machine B of the same user, and
the same call naming another user's machine is refused.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_infra.enums.enum_machine_route_outcome import EnumMachineRouteOutcome
from omnibase_infra.handlers.boot_machine_route_services import (
    register_machine_route_services,
)
from omnibase_infra.handlers.handler_machine_route import HandlerMachineRoute
from omnibase_infra.models.machine_route.model_machine_route_request import (
    ModelMachineRouteRequest,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.enum_gateway_session_status import (
    EnumGatewaySessionStatus,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_attach_config import (
    ModelGatewayAttachConfig,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_session import (
    ModelGatewaySession,
)
from omnibase_infra.nodes.node_gateway_attach_effect.services.store_gateway_session_memory import (
    StoreGatewaySessionMemory,
)

pytestmark = pytest.mark.integration

USER_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
USER_B = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


def _session(tenant: UUID, machine: str) -> ModelGatewaySession:
    now = datetime.now(UTC)
    return ModelGatewaySession.model_validate(
        {
            "session_id": uuid4(),
            "tenant_id": tenant,
            "tenant_slug": "slug",
            "principal_id": "p",
            "keycloak_client_id": "c",
            "edge_instance_id": machine,
            "status": EnumGatewaySessionStatus.ACTIVE,
            "attached_at": now,
            "last_heartbeat_at": now,
            "expires_at": now + timedelta(hours=1),
        }
    )


async def _booted_handler(
    *sessions: ModelGatewaySession,
) -> HandlerMachineRoute:
    store = StoreGatewaySessionMemory()
    for s in sessions:
        await store.put(s)
    container = ModelONEXContainer()
    deps: dict[str, dict[str, object]] = {
        "HandlerGatewayAttach": {
            "config": ModelGatewayAttachConfig(),
            "session_store": store,
        }
    }
    await register_machine_route_services(container, deps)
    return HandlerMachineRoute(container)


@pytest.mark.asyncio
async def test_booted_route_reaches_same_user_and_refuses_other_user() -> None:
    a = _session(USER_A, "machine-a")
    b = _session(USER_A, "machine-b")
    x = _session(USER_B, "machine-x")
    handler = await _booted_handler(a, b, x)

    reached = await handler.handle(
        ModelMachineRouteRequest(
            caller_session_id=a.session_id, target_edge_instance="machine-b"
        )
    )
    refused = await handler.handle(
        ModelMachineRouteRequest(
            caller_session_id=a.session_id, target_edge_instance="machine-x"
        )
    )

    assert reached.outcome is EnumMachineRouteOutcome.ROUTED
    assert reached.target_session_id == b.session_id
    assert refused.outcome is EnumMachineRouteOutcome.TARGET_UNAVAILABLE
    assert refused.target_session_id is None

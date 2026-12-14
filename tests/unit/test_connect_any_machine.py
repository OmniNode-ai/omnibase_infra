# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""AC2 (OMN-27548): a call reaches another machine of the same user, never another user's."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from omnibase_core.models.container.model_onex_container import ModelONEXContainer
from omnibase_infra.enums.enum_machine_route_outcome import (
    EnumMachineRouteOutcome,
)
from omnibase_infra.handlers.handler_machine_route import (
    HandlerMachineRoute,
    MachineSessionDroppedError,
)
from omnibase_infra.models.dispatch.model_system_clock import ModelSystemClock
from omnibase_infra.models.machine_route.model_machine_route_request import (
    ModelMachineRouteRequest,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.enum_gateway_session_status import (
    EnumGatewaySessionStatus,
)
from omnibase_infra.nodes.node_gateway_attach_effect.models.model_gateway_session import (
    ModelGatewaySession,
)
from omnibase_infra.nodes.node_gateway_attach_effect.services.store_gateway_session_memory import (
    StoreGatewaySessionMemory,
)
from omnibase_infra.protocols.protocol_clock import ProtocolClock
from omnibase_infra.protocols.protocol_machine_directory import (
    ProtocolMachineDirectory,
)

pytestmark = pytest.mark.unit

USER_A = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
USER_B = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")


def _session(tenant: UUID, machine: str, **overrides: object) -> ModelGatewaySession:
    now = datetime.now(UTC)
    base: dict[str, object] = {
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
    base.update(overrides)
    return ModelGatewaySession.model_validate(base)


async def _setup(
    *sessions: ModelGatewaySession,
) -> tuple[HandlerMachineRoute, StoreGatewaySessionMemory]:
    store = StoreGatewaySessionMemory()
    for s in sessions:
        await store.put(s)
    container = ModelONEXContainer()
    assert container.service_registry is not None
    store_key: type[object] = ProtocolMachineDirectory
    clock_key: type[object] = ProtocolClock
    await container.service_registry.register_instance(store_key, store)
    await container.service_registry.register_instance(clock_key, ModelSystemClock())
    return HandlerMachineRoute(container), store


def _req(caller: ModelGatewaySession, target: str) -> ModelMachineRouteRequest:
    return ModelMachineRouteRequest(
        caller_session_id=caller.session_id, target_edge_instance=target
    )


async def test_same_user_machine_is_reached() -> None:
    a, b = _session(USER_A, "machine-a"), _session(USER_A, "machine-b")
    handler, _ = await _setup(a, b)
    out = await handler.handle(_req(a, "machine-b"))
    assert out.outcome is EnumMachineRouteOutcome.ROUTED
    assert out.target_session_id == b.session_id


async def test_other_users_machine_is_refused_like_an_unknown_one() -> None:
    a = _session(USER_A, "machine-a")
    other = _session(USER_B, "machine-x")
    handler, _ = await _setup(a, other)
    refused = await handler.handle(_req(a, "machine-x"))
    unknown = await handler.handle(_req(a, "no-such-machine"))
    assert refused.outcome is EnumMachineRouteOutcome.TARGET_UNAVAILABLE
    assert refused.target_session_id is None
    assert refused.reason == unknown.reason
    assert unknown.outcome is EnumMachineRouteOutcome.TARGET_UNAVAILABLE


@pytest.mark.parametrize(
    "status",
    [
        EnumGatewaySessionStatus.DETACHED,
        EnumGatewaySessionStatus.REVOKED,
        EnumGatewaySessionStatus.EXPIRED,
        EnumGatewaySessionStatus.QUARANTINED,
    ],
)
async def test_offline_machine_is_refused_at_once_and_never_hangs(
    status: EnumGatewaySessionStatus,
) -> None:
    a = _session(USER_A, "machine-a")
    b = _session(USER_A, "machine-b", status=status)
    handler, _ = await _setup(a, b)
    out = await asyncio.wait_for(handler.handle(_req(a, "machine-b")), timeout=1.0)
    assert out.outcome is EnumMachineRouteOutcome.TARGET_UNAVAILABLE


async def test_past_expiry_while_marked_active_is_offline() -> None:
    a = _session(USER_A, "machine-a")
    b = _session(
        USER_A, "machine-b", expires_at=datetime.now(UTC) - timedelta(seconds=1)
    )
    handler, _ = await _setup(a, b)
    out = await handler.handle(_req(a, "machine-b"))
    assert out.outcome is EnumMachineRouteOutcome.TARGET_UNAVAILABLE


async def test_two_machines_of_one_user_are_told_apart() -> None:
    a = _session(USER_A, "machine-a")
    b = _session(USER_A, "machine-b")
    c = _session(USER_A, "machine-c")
    handler, _ = await _setup(a, b, c)
    to_b = await handler.handle(_req(a, "machine-b"))
    to_c = await handler.handle(_req(a, "machine-c"))
    assert to_b.target_session_id == b.session_id
    assert to_c.target_session_id == c.session_id
    assert to_b.target_session_id != to_c.target_session_id


async def test_caller_without_active_session_is_refused() -> None:
    a = _session(USER_A, "machine-a", status=EnumGatewaySessionStatus.DETACHED)
    b = _session(USER_A, "machine-b")
    handler, _ = await _setup(a, b)
    out = await handler.handle(_req(a, "machine-b"))
    assert out.outcome is EnumMachineRouteOutcome.CALLER_NOT_ATTACHED


async def test_unknown_caller_session_is_refused() -> None:
    b = _session(USER_A, "machine-b")
    handler, _ = await _setup(b)
    out = await handler.handle(
        ModelMachineRouteRequest(
            caller_session_id=uuid4(), target_edge_instance="machine-b"
        )
    )
    assert out.outcome is EnumMachineRouteOutcome.CALLER_NOT_ATTACHED


async def test_session_dropping_mid_call_ends_with_a_named_error() -> None:
    a, b = _session(USER_A, "machine-a"), _session(USER_A, "machine-b")
    handler, store = await _setup(a, b)
    routed = await handler.handle(_req(a, "machine-b"))
    await handler.confirm_target_attached(routed)  # still attached: no error
    await store.delete(b.session_id)
    with pytest.raises(MachineSessionDroppedError):
        await handler.confirm_target_attached(routed)


async def test_store_lists_only_one_tenants_sessions() -> None:
    a, b, x = (
        _session(USER_A, "m1"),
        _session(USER_A, "m2"),
        _session(USER_B, "m3"),
    )
    store = StoreGatewaySessionMemory()
    for s in (a, b, x):
        await store.put(s)
    listed = await store.list_by_tenant(USER_A)
    assert {s.session_id for s in listed} == {a.session_id, b.session_id}

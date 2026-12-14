# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler for gateway.route -- reach another connected machine of the same user.

OMN-27548. A machine is one attached gateway session. The route reads the
caller's own session, lists only that tenant's sessions and picks the ACTIVE,
unexpired one whose ``edge_instance_id`` equals the target. The user boundary
is the tenant filter: another user's machine is never a candidate, and its
refusal is the same answer as an unknown machine.

The constructor takes only the container; the session store and the clock are
registered in the container by the kernel.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_infra_transport_type import EnumInfraTransportType
from omnibase_infra.enums.enum_machine_route_outcome import (
    EnumMachineRouteOutcome,
)
from omnibase_infra.errors import ContainerWiringError, ModelInfraErrorContext
from omnibase_infra.models.machine_route.model_machine_route_request import (
    ModelMachineRouteRequest,
)
from omnibase_infra.models.machine_route.model_machine_route_response import (
    ModelMachineRouteResponse,
)
from omnibase_infra.protocols.protocol_clock import ProtocolClock
from omnibase_infra.protocols.protocol_machine_directory import (
    ProtocolMachineDirectory,
)
from omnibase_infra.protocols.protocol_machine_session import ProtocolMachineSession

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer

__all__ = ["HandlerMachineRoute", "MachineSessionDroppedError"]

TARGET_UNAVAILABLE_REASON = "target machine is not available"
# The attach node's EnumGatewaySessionStatus.ACTIVE value, compared as text so the
# route imports nothing from the node.
ACTIVE_STATUS = "ACTIVE"
CALLER_NOT_ATTACHED_REASON = "caller has no active attached session"


def _unwired(protocol_name: str) -> ContainerWiringError:
    context = ModelInfraErrorContext.with_correlation(
        transport_type=EnumInfraTransportType.RUNTIME,
        operation="gateway.route",
    )
    return ContainerWiringError(
        f"{protocol_name} is not registered in the container", context=context
    )


class MachineSessionDroppedError(Exception):
    """The routed machine's session ended before the call finished."""


def _live(session: ProtocolMachineSession, now: datetime) -> bool:
    return session.status == ACTIVE_STATUS and now < session.expires_at


class HandlerMachineRoute:
    """Resolve a target machine inside the caller's own tenant."""

    def __init__(self, container: ModelONEXContainer) -> None:
        self._container = container

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.EFFECT

    async def _store(self) -> ProtocolMachineDirectory:
        key: type[object] = ProtocolMachineDirectory
        store = await self._container.get_service_async(key)
        if not isinstance(store, ProtocolMachineDirectory):
            raise _unwired("ProtocolMachineDirectory")
        return store

    async def _now(self) -> datetime:
        key: type[object] = ProtocolClock
        clock = await self._container.get_service_async(key)
        if not isinstance(clock, ProtocolClock):
            raise _unwired("ProtocolClock")
        return clock.now()

    async def handle(
        self, request: ModelMachineRouteRequest
    ) -> ModelMachineRouteResponse:
        store = await self._store()
        now = await self._now()
        caller = await store.get(request.caller_session_id)
        if caller is None or not _live(caller, now):
            return ModelMachineRouteResponse(
                outcome=EnumMachineRouteOutcome.CALLER_NOT_ATTACHED,
                reason=CALLER_NOT_ATTACHED_REASON,
            )
        candidates = [
            s
            for s in await store.list_by_tenant(caller.tenant_id)
            if s.edge_instance_id == request.target_edge_instance and _live(s, now)
        ]
        if not candidates:
            return ModelMachineRouteResponse(
                outcome=EnumMachineRouteOutcome.TARGET_UNAVAILABLE,
                reason=TARGET_UNAVAILABLE_REASON,
            )
        target = max(candidates, key=lambda s: s.attached_at)
        return ModelMachineRouteResponse(
            outcome=EnumMachineRouteOutcome.ROUTED,
            target_session_id=target.session_id,
        )

    async def confirm_target_attached(self, routed: ModelMachineRouteResponse) -> None:
        """Raise ``MachineSessionDroppedError`` when the routed session is gone or no longer live."""
        if routed.target_session_id is None:
            raise MachineSessionDroppedError("route names no target session")
        store = await self._store()
        target = await store.get(routed.target_session_id)
        if target is None or not _live(target, await self._now()):
            raise MachineSessionDroppedError(
                f"machine session {routed.target_session_id} ended during the call"
            )

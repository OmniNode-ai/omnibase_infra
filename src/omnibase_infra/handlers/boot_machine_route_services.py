# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Register the services ``HandlerMachineRoute`` reads from the container (OMN-27548).

The route handler's constructor takes only the container. The kernel's boot
step registers the SAME session store the gateway attach handlers share (as the
machine directory) and the system clock before the handler is wired.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omnibase_infra.models.dispatch.model_system_clock import SYSTEM_CLOCK
from omnibase_infra.protocols.protocol_clock import ProtocolClock
from omnibase_infra.protocols.protocol_machine_directory import (
    ProtocolMachineDirectory,
)

if TYPE_CHECKING:
    from omnibase_core.models.container.model_onex_container import ModelONEXContainer

# The explicit-dependency entry whose ``session_store`` the attach handlers share.
GATEWAY_STORE_OWNER = "HandlerGatewayAttach"


async def register_machine_route_services(
    container: ModelONEXContainer,
    dependencies: dict[str, dict[str, object]] | None,
) -> None:
    """Put the shared session store and the clock in the container, when there is a store."""
    registry = container.service_registry
    owner = (dependencies or {}).get(GATEWAY_STORE_OWNER)
    if registry is None or owner is None:
        return
    directory_key: type[object] = ProtocolMachineDirectory
    clock_key: type[object] = ProtocolClock
    await registry.register_instance(directory_key, owner["session_store"])
    await registry.register_instance(clock_key, SYSTEM_CLOCK)


__all__ = ["GATEWAY_STORE_OWNER", "register_machine_route_services"]

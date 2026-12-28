# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the delegation dispatch port needs from its terminal handler (OMN-18925)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from omnibase_infra.models.delegation.model_delegation_dispatch_terminal_request import (
    ModelDelegationDispatchTerminalRequest,
)
from omnibase_infra.models.delegation.model_delegation_dispatch_terminal_result import (
    ModelDelegationDispatchTerminalResult,
)
from omnibase_infra.runtime.runtime_local_ingress import ModelRuntimeLocalIngressRoute


@runtime_checkable
class ProtocolDelegationDispatchTerminal(Protocol):
    """Turns a dispatched run's terminal into its result and numbered steps."""

    async def handle(
        self,
        request: ModelDelegationDispatchTerminalRequest,
        *,
        routes: Mapping[str, ModelRuntimeLocalIngressRoute],
    ) -> ModelDelegationDispatchTerminalResult: ...


__all__ = ["ProtocolDelegationDispatchTerminal"]

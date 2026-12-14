# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read view of the attached machines of users, for the machine route (OMN-27548).

A machine is one attached gateway session. The route handler reads sessions
through this structural view so it imports nothing from the gateway attach
node; the attach node's session store satisfies it as it is.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol, runtime_checkable
from uuid import UUID


@runtime_checkable
class ProtocolMachineSession(Protocol):
    """The fields of an attached session the route reads."""

    @property
    def session_id(self) -> UUID: ...

    @property
    def tenant_id(self) -> UUID: ...

    @property
    def edge_instance_id(self) -> str: ...

    @property
    def status(self) -> str: ...

    @property
    def attached_at(self) -> datetime: ...

    @property
    def expires_at(self) -> datetime: ...


@runtime_checkable
class ProtocolMachineDirectory(Protocol):
    """Sessions by id and by tenant (user)."""

    async def get(self, session_id: UUID) -> ProtocolMachineSession | None: ...

    async def list_by_tenant(self, tenant_id: UUID) -> list[ProtocolMachineSession]: ...


__all__ = ["ProtocolMachineDirectory", "ProtocolMachineSession"]

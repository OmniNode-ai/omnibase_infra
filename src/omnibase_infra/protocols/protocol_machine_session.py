# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The fields of an attached machine session the machine route reads (OMN-27548)."""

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


__all__ = ["ProtocolMachineSession"]

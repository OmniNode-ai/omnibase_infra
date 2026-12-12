# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime bus surface a boot starts (OMN-24559)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

__all__: list[str] = ["ProtocolStartableBus"]


@runtime_checkable
class ProtocolStartableBus(Protocol):
    """A runtime bus that a boot starts before its producer is used."""

    async def start(self) -> None:
        """Start the bus."""
        ...

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler lifespan protocol the HTTP ingress honours (OMN-21288)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolHttpIngressLifespan(Protocol):
    """Optional handler hooks for pools and publishers the handler owns."""

    async def startup(self) -> None: ...

    async def shutdown(self) -> None: ...


__all__: list[str] = ["ProtocolHttpIngressLifespan"]

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Protocols the HTTP ingress resolves lazily (OMN-21288)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolHttpIngressSecrets(Protocol):
    """Resolves a logical secret name on first use; None when it is not set."""

    async def resolve(self, name: str) -> str | None: ...


@runtime_checkable
class ProtocolHttpIngressIdentity(Protocol):
    """Resolves the caller's tenant id from request headers; None when unknown."""

    async def resolve(self, headers: Mapping[str, str]) -> str | None: ...


@runtime_checkable
class ProtocolHttpIngressLifespan(Protocol):
    """Optional handler hooks for pools and publishers the handler owns."""

    async def startup(self) -> None: ...

    async def shutdown(self) -> None: ...


__all__: list[str] = [
    "ProtocolHttpIngressIdentity",
    "ProtocolHttpIngressLifespan",
    "ProtocolHttpIngressSecrets",
]

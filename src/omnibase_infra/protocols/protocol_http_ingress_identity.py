# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tenant identity protocol the HTTP ingress resolves lazily (OMN-21288)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolHttpIngressIdentity(Protocol):
    """Resolves the caller's tenant id from request headers; None when unknown."""

    async def resolve(self, headers: Mapping[str, str]) -> str | None: ...


__all__: list[str] = ["ProtocolHttpIngressIdentity"]

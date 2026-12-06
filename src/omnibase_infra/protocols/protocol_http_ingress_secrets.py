# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Secret resolver protocol the HTTP ingress resolves lazily (OMN-21288)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ProtocolHttpIngressSecrets(Protocol):
    """Resolves a logical secret name on first use; None when it is not set."""

    async def resolve(self, name: str) -> str | None: ...


__all__: list[str] = ["ProtocolHttpIngressSecrets"]

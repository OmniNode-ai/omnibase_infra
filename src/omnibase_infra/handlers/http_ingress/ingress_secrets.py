# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lazy secret source of the HTTP ingress, backed by the runtime's SecretResolver (OMN-21288)."""

from __future__ import annotations

from omnibase_infra.runtime.secret_resolver import SecretResolver


class ResolverIngressSecrets:
    """Resolves a route's logical secret name through ``SecretResolver`` on use."""

    def __init__(self, resolver: SecretResolver) -> None:
        self._resolver = resolver

    async def resolve(self, name: str) -> str | None:
        secret = await self._resolver.get_secret_async(name, required=False)
        return secret.get_secret_value() if secret is not None else None


__all__: list[str] = ["ResolverIngressSecrets"]

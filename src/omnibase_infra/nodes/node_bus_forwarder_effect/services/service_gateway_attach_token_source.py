# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Attach-token source for the forwarder's HTTPS legs (OMN-27802).

The gateway's attach token lives at most 900 seconds, so a leg that kept one
stored value would lose its session and every pull at the first expiry. This
source holds the machine credential the secret store resolves by reference and
hands each call a token that ``GatewayTokenMinter.token_for`` has re-minted
inside its skew window. The clock is injected; the class never reads it.

The call returns ``None`` when the credential does not resolve to a usable
document or the mint is refused. Every consumer already ends a call with
``InfraUnavailableError`` on ``None`` and sends nothing, so an unresolved or
refused mint can never put an empty or stale token on the wire.

Named ``Node*`` for the reason ``NodeLaneMirrorBusSource`` is: ``Service*`` is a
hard-fail shape under the OMN-14350 lifecycle-class ratchet.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime

import httpx
from pydantic import ValidationError

from omnibase_core.errors.model_onex_error import ModelOnexError
from omnibase_infra.gateway.client.gateway_token_minter import GatewayTokenMinter
from omnibase_infra.gateway.models.model_gateway_credential import (
    ModelGatewayCredential,
)
from omnibase_infra.protocols.protocol_gateway_transport import (
    ProtocolGatewayTransport,
)


class NodeGatewayAttachTokenSource:
    """Async ``resolve_token`` callable that returns a currently valid attach token."""

    def __init__(
        self,
        *,
        resolve_credential: Callable[[], Awaitable[str | None]],
        transport: ProtocolGatewayTransport,
        now: Callable[[], datetime],
    ) -> None:
        self._resolve_credential = resolve_credential
        self._transport = transport
        self._now = now
        self._document = ""
        self._minter: GatewayTokenMinter | None = None

    async def __call__(self) -> str | None:
        """The attach token valid now, or ``None`` when none can be had."""
        return await self._token(force_refresh=False)

    async def mint_fresh(self) -> str | None:
        """A newly minted attach token, or ``None`` when none can be had.

        For the attach call: the gateway ends a session when the token it was
        attached with ends, so a cached token buys only its remaining life. The
        new token replaces the cached one.
        """
        return await self._token(force_refresh=True)

    async def _token(self, *, force_refresh: bool) -> str | None:
        minter = await self._minter_for_current_credential()
        if minter is None:
            return None
        try:
            minted = await minter.token_for(
                now=self._now(), force_refresh=force_refresh
            )
        except (ModelOnexError, httpx.HTTPError):
            return None
        return minted.access_token.get_secret_value()

    async def _minter_for_current_credential(self) -> GatewayTokenMinter | None:
        """Resolved per call, so a rotated credential is picked up without a restart."""
        document = await self._resolve_credential()
        if not document:
            return None
        if document != self._document or self._minter is None:
            try:
                credential = ModelGatewayCredential.model_validate_json(document)
            except ValidationError:
                return None
            self._minter = GatewayTokenMinter(
                transport=self._transport, credential=credential
            )
            self._document = document
        return self._minter


def build_attach_token_source(
    *,
    resolve_secret: Callable[[str], Awaitable[str | None]],
    credential_ref: str,
    transport: ProtocolGatewayTransport,
    now: Callable[[], datetime],
) -> NodeGatewayAttachTokenSource:
    """The token source for one declared ``credential_ref``; the clock is the caller's."""
    return NodeGatewayAttachTokenSource(
        resolve_credential=lambda: resolve_secret(credential_ref),
        transport=transport,
        now=now,
    )


__all__ = ["NodeGatewayAttachTokenSource", "build_attach_token_source"]

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Attach-token source for the forwarder's HTTPS legs (OMN-27802).

The cloud gateway's attach token lives at most 900 seconds. The store holds the
machine credential (the JSON form of ``ModelGatewayCredential``), not a token;
this source mints an attach token from it through ``GatewayTokenMinter`` (cached,
re-minted inside the skew window) and hands the pull, the session routes and the
outbound publish a valid one on every call.

A credential that does not resolve or parse, or a refused mint, is
``InfraUnavailableError``: nothing is sent with an empty or stale token.

Named ``Node*`` for the reason ``NodeGatewayHttpsInboundSource`` is.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime

from pydantic import ValidationError

from omnibase_core.errors.model_onex_error import ModelOnexError
from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.gateway.client.gateway_token_minter import GatewayTokenMinter
from omnibase_infra.gateway.models.model_gateway_credential import (
    ModelGatewayCredential,
)
from omnibase_infra.protocols.protocol_gateway_transport import (
    ProtocolGatewayTransport,
)


class NodeGatewayAttachTokenSource:
    """Returns a currently valid attach token on each call."""

    def __init__(
        self,
        *,
        resolve_credential: Callable[[], Awaitable[str | None]],
        transport: ProtocolGatewayTransport,
        clock: Callable[[], datetime] = GatewayTokenMinter.utc_now,
    ) -> None:
        self._resolve_credential = resolve_credential
        self._transport = transport
        self._clock = clock
        self._raw = ""
        self._minter: GatewayTokenMinter | None = None

    async def __call__(self) -> str:
        minter = await self._minter_for_stored_credential()
        try:
            token = await minter.token_for(now=self._clock())
        except ModelOnexError as exc:
            # The minter's message never carries the secret or a remote body.
            raise InfraUnavailableError(
                f"gateway attach token mint was refused: {exc.message}"
            ) from None
        return token.access_token.get_secret_value()

    async def _minter_for_stored_credential(self) -> GatewayTokenMinter:
        raw = await self._resolve_credential()
        if not raw:
            raise InfraUnavailableError(
                "gateway machine credential did not resolve; nothing was sent"
            )
        if self._minter is None or raw != self._raw:
            try:
                credential = ModelGatewayCredential.model_validate_json(raw)
            except ValidationError as exc:
                faults = "; ".join(
                    ".".join(map(str, error["loc"]))
                    for error in exc.errors(include_input=False, include_url=False)
                )
                raise InfraUnavailableError(
                    f"gateway machine credential is malformed ({faults})"
                ) from None
            self._minter = GatewayTokenMinter(
                transport=self._transport, credential=credential
            )
            self._raw = raw
        return self._minter


def attach_token_resolver(
    resolve_secret: Callable[[str], Awaitable[str | None]],
    *,
    credential_ref: str,
    transport: ProtocolGatewayTransport,
) -> Callable[[str], Awaitable[str | None]]:
    """A ``resolve_secret`` that answers ``credential_ref`` with a fresh attach token."""
    source = NodeGatewayAttachTokenSource(
        resolve_credential=lambda: resolve_secret(credential_ref), transport=transport
    )

    async def resolve(logical_name: str) -> str | None:
        if logical_name == credential_ref:
            return await source()
        return await resolve_secret(logical_name)

    return resolve


__all__ = ["NodeGatewayAttachTokenSource", "attach_token_resolver"]

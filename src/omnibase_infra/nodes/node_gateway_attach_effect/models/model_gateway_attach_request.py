# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Attach request -- the edge dials in with a client-credentials token."""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    field_validator,
)

ServedModelId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)
]


class ModelGatewayAttachRequest(BaseModel):
    """Input to ``gateway.attach``: one edge presenting a bearer token."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Raw access token obtained by the edge via the Keycloak client_credentials
    # grant against its per-tenant confidential client. Never logged verbatim
    # by any handler in this node.
    # OMN-18385: ``SecretStr``, not ``str``. This model is reconstructed
    # from a bus payload and is re-serialised into logs, error contexts and
    # dead-letter envelopes; ``SecretStr`` renders as a mask in every one of
    # those. Two customer bearer tokens reached
    # onex.dlq.omnibase-infra.commands.v1 in cleartext (offsets 137/138,
    # onex-dev) because this field was a plain string. The handler reads the
    # real value with ``.get_secret_value()`` at its single unwrap point.
    access_token: SecretStr = Field(min_length=1)
    # Caller-declared edge instance identity (host label), used only for
    # session bookkeeping/observability -- never trusted for authorization,
    # which is derived entirely from the validated token claims.
    edge_instance_id: str = Field(min_length=1, max_length=255)
    # OMN-28106: the models this machine says it serves, read by the machine from
    # its own endpoint. Empty from a machine that serves none or sends no list.
    # Caller-declared like the name above: it lets the cloud address this
    # tenant's own request to this tenant's own machine and authorizes nothing.
    served_models: tuple[ServedModelId, ...] = ()

    @field_validator("served_models")
    @classmethod
    def _names_each_model_once(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("served_models names a model more than once")
        return value


__all__ = ["ModelGatewayAttachRequest", "ServedModelId"]

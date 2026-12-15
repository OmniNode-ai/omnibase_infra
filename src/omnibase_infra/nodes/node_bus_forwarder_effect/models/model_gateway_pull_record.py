# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One record of a cloud batch-pull answer (OMN-27600)."""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from omnibase_core.models.contracts.model_ingest_contract import compute_event_id
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_topic_transform import (
    resolve_tenant_from_wire_topic,
    validate_canonical_topic,
)


class ModelGatewayPullRecord(BaseModel):
    """A pulled record, decoded to bytes and checked against its own ``event_id``.

    The encoding is the one batch-ingest takes: base64 key and value, text
    headers. ``event_id`` is recomputed with the shared ingest contract, so a
    record whose bytes differ from what the cloud named is never published.
    """

    # An added response field must not stop every machine already deployed.
    model_config = ConfigDict(frozen=True, extra="ignore")

    event_digest: str = Field(alias="event_id")
    topic: str
    key: bytes | None
    value: bytes
    headers: Mapping[str, bytes]

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, value: str) -> str:
        # A tenant-prefixed topic keeps its prefix: whose prefix it is, is the
        # forwarder's tenant check, which refuses a foreign one by name.
        tenant, canonical = resolve_tenant_from_wire_topic(value)
        if tenant is None:
            validate_canonical_topic(canonical)
        return value

    @field_validator("key", "value", mode="before")
    @classmethod
    def _decode_base64(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("pulled key and value must be base64 text")
        try:
            return base64.b64decode(value, validate=True)
        except binascii.Error as exc:
            raise ValueError("pulled key and value must be base64 text") from exc

    @field_validator("headers", mode="before")
    @classmethod
    def _encode_headers(cls, value: object) -> object:
        if not isinstance(value, Mapping) or not all(
            isinstance(name, str) and isinstance(text, str)
            for name, text in value.items()
        ):
            raise ValueError("pulled headers must map text to text")
        return {name: text.encode("utf-8") for name, text in value.items()}

    @model_validator(mode="after")
    def _validate_event_id(self) -> ModelGatewayPullRecord:
        if (
            compute_event_id(self.topic, self.key, self.value, self.headers)
            != self.event_digest
        ):
            raise ValueError("event_id does not match the pulled record")
        return self


__all__ = ["ModelGatewayPullRecord"]

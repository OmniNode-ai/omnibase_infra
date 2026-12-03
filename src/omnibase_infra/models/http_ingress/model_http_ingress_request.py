# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Standard request carrier a route handler's request model may draw from (OMN-21288)."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelHttpIngressRequest(BaseModel):
    """What the ingress knows about one request after the cap and auth checks.

    A handler's own request model names the fields it wants. The ingress fills
    each from: these carrier fields, the route's ``request_headers``, path
    parameters, query parameters, then the JSON body's top-level keys. A
    request the model refuses answers 400.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    method: str
    path: str
    path_params: dict[str, str] = Field(default_factory=dict)
    query: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    body: bytes = b""
    tenant_id: UUID | None = None
    correlation_id: UUID | None = None


__all__: list[str] = ["ModelHttpIngressRequest"]

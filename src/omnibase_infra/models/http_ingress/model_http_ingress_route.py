# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The one contract shape for a runtime-owned HTTP route (OMN-21288).

A node declares routes in its ``contract.yaml`` under ``http_route`` (one
mapping) or ``http_routes`` (a list of mappings). Both hold this model. Two
spellings of the same route are read: ``methods`` / ``auth`` and the older
``method`` / ``authorization`` (``tenant`` or ``anonymous``). A handler is
``{module, name}`` or ``{module, class}``. Keys the model does not own (a
handler's own settings such as ``projection`` or ``limit``) are ignored. A route
always declares its auth: an undeclared one is refused, never defaulted open::

    http_routes:
      - operation: receive
        methods: [POST]
        path: /v1/github/webhook
        handler: {module: pkg.handlers.handler_x, name: HandlerX}
        auth: hmac_body
        auth_secret: GITHUB_WEBHOOK_SECRET
        max_body_bytes: 700000
        request_headers: {event: x-github-event}
"""

from __future__ import annotations

import re
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from omnibase_infra.enums.enum_http_ingress_auth import EnumHttpIngressAuth
from omnibase_infra.models.http_ingress.model_http_ingress_cors import (
    ModelHttpIngressCors,
)
from omnibase_infra.models.http_ingress.model_http_ingress_target import (
    ModelHttpIngressTarget,
)

_PATH = re.compile(
    r"^/([A-Za-z0-9._~\-]+|\{[a-z_][a-z0-9_]*\})?(/([A-Za-z0-9._~\-]+|\{[a-z_][a-z0-9_]*\}))*$"
)
_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_AUTHORIZATION = {
    "anonymous": EnumHttpIngressAuth.ANONYMOUS.value,
    "tenant": EnumHttpIngressAuth.TENANT_IDENTITY.value,
}


class ModelHttpIngressRoute(BaseModel):
    """One path served for one or more methods by one handler."""

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    operation: str = ""
    methods: tuple[str, ...] = Field(..., min_length=1)
    path: str
    handler: ModelHttpIngressTarget
    auth: EnumHttpIngressAuth
    auth_secret: str = Field(
        default="",
        description="Logical secret name for bearer_token and hmac_body, resolved on first use.",
    )
    signature_header: str = "x-hub-signature-256"
    request_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Request-model field name -> request header it is read from.",
    )
    max_body_bytes: int = Field(default=1_048_576, ge=0)
    cors: ModelHttpIngressCors | None = None

    @model_validator(mode="before")
    @classmethod
    def _read_both_spellings(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        block = dict(data)
        if "method" in block:
            if "methods" in block:
                raise ValueError("declare method or methods, not both")
            block["methods"] = (block.pop("method"),)
        if "authorization" in block:
            if "auth" in block:
                raise ValueError("declare auth or authorization, not both")
            word = block.pop("authorization")
            if word not in _AUTHORIZATION:
                raise ValueError(f"authorization {word!r} is not tenant or anonymous")
            block["auth"] = _AUTHORIZATION[word]
        handler = block.get("handler")
        if isinstance(handler, dict) and "class" in handler:
            handler = {k: v for k, v in handler.items() if k != "class"} | {
                "name": handler["class"]
            }
        if isinstance(handler, dict):
            handler = {k: handler[k] for k in ("module", "name") if k in handler}
        block["handler"] = handler
        return block

    @field_validator("methods")
    @classmethod
    def _methods(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - _METHODS)
        if unknown or len(set(value)) != len(value):
            raise ValueError(f"methods must be unique members of {sorted(_METHODS)}")
        return value

    @field_validator("path")
    @classmethod
    def _path(cls, value: str) -> str:
        if not _PATH.match(value) or (value != "/" and value.endswith("/")):
            raise ValueError("path must be absolute, without a trailing slash")
        return value

    @field_validator("request_headers")
    @classmethod
    def _headers(cls, value: dict[str, str]) -> dict[str, str]:
        return {field: header.lower() for field, header in value.items()}

    @model_validator(mode="after")
    def _secret_for_mode(self) -> Self:
        needs = self.auth in {
            EnumHttpIngressAuth.BEARER_TOKEN,
            EnumHttpIngressAuth.HMAC_BODY,
        }
        if needs and not self.auth_secret:
            raise ValueError(f"auth {self.auth.value} requires auth_secret")
        if not needs and self.auth_secret:
            raise ValueError(f"auth {self.auth.value} takes no auth_secret")
        return self


__all__: list[str] = ["ModelHttpIngressRoute"]

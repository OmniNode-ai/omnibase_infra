# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Authentication modes a runtime-owned HTTP route can declare (OMN-21288)."""

from __future__ import annotations

from enum import StrEnum


class EnumHttpIngressAuth(StrEnum):
    """How the HTTP ingress authenticates a request before the handler runs."""

    ANONYMOUS = "anonymous"
    TENANT_IDENTITY = "tenant_identity"
    BEARER_TOKEN = "bearer_token"
    HMAC_BODY = "hmac_body"


__all__: list[str] = ["EnumHttpIngressAuth"]

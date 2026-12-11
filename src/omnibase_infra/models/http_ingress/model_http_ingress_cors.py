# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Declared CORS option of one ingress route (OMN-21288)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelHttpIngressCors(BaseModel):
    """Origins, headers and cache age a route allows cross-origin callers.

    A route without this block answers no CORS header and no preflight.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    allow_origins: tuple[str, ...] = Field(..., min_length=1)
    allow_headers: tuple[str, ...] = ()
    max_age_seconds: int = Field(default=600, ge=0)


__all__: list[str] = ["ModelHttpIngressCors"]

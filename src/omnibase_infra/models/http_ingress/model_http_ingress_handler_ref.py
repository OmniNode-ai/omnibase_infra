# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler binding of one ingress route (OMN-21288)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelHttpIngressHandlerRef(BaseModel):
    """The handler class a route dispatches to, by module and class name."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    module: str = Field(..., pattern=r"^[A-Za-z_][A-Za-z0-9_.]*$")
    name: str = Field(..., pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


__all__: list[str] = ["ModelHttpIngressHandlerRef"]

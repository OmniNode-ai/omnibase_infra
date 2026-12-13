# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One host's verdict against the pin.

Ticket: OMN-27245
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelLabStableHostVerdict(BaseModel):
    """``drift`` outranks ``unhealthy``: a wrong digest is never called down."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    host: str = Field(min_length=1)
    state: Literal["ok", "drift", "unhealthy"]
    reason: str = Field(min_length=1)

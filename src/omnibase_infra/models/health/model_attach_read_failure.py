# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelAttachReadFailure (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelAttachReadFailure(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error_type: str
    error_text: str

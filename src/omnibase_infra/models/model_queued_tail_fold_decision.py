# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether a queued command is already in the build that starts, and why (OMN-26369)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelQueuedTailFoldDecision(BaseModel):
    """``carried`` is true only with a reason that names what the build carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    carried: bool
    reason: str

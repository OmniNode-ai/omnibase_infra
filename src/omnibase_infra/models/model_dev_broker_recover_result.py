# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The terminal reading of one dev broker recovery (OMN-27398)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelDevBrokerRecoverResult(BaseModel):
    """The broker container restarted and the health it read afterwards."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    container: str
    health: str
    waited_seconds: float

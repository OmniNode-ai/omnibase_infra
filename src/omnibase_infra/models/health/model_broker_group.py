# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelBrokerGroup (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelBrokerGroup(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    group: str
    state: str

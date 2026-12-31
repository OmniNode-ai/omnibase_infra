# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelExpectedGroup (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelExpectedGroup(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract: str
    topic: str
    base_group: str
    effective_group: str
    contract_known: bool = True

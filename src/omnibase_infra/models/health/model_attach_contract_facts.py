# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelAttachContractFacts (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelAttachContractFacts(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    subscribe_topics: tuple[str, ...]
    plugin_managed: bool = False
    has_handler_routing: bool = True

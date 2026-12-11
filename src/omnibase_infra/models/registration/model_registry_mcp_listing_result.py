# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verdict of the MCP listing predicate for one row (OMN-26842)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_registry_listing_reason import EnumRegistryListingReason


class ModelRegistryMcpListingResult(BaseModel):
    """Whether the row is listed, and the clause that decided it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    listable: bool
    reason: EnumRegistryListingReason

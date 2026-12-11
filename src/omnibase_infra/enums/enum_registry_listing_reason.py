# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Why a registry row is or is not listed as an MCP tool source (OMN-26842)."""

from __future__ import annotations

from enum import StrEnum


class EnumRegistryListingReason(StrEnum):
    """The first listing-predicate clause that decided a row."""

    LISTABLE = "listable"
    NOT_ACTIVE = "not_active"
    WITHDRAWN = "withdrawn"
    NOT_MCP_ENABLED = "not_mcp_enabled"
    LEGACY_UNSTAMPED = "legacy_unstamped"
    UNSTAMPED_AFTER_COMMIT = "unstamped_after_commit"
    PENDING_COMMIT = "pending_commit"
    SUPERSEDED = "superseded"
    OUTSIDE_SEALED_ROSTER = "outside_sealed_roster"

    @property
    def is_listable(self) -> bool:
        """Whether a row decided by this clause is listed."""
        return self in {
            EnumRegistryListingReason.LISTABLE,
            EnumRegistryListingReason.LEGACY_UNSTAMPED,
        }

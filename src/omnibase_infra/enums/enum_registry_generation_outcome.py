# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What one generation event did to the announcer's state (OMN-26842)."""

from __future__ import annotations

from enum import StrEnum


class EnumRegistryGenerationOutcome(StrEnum):
    """Only COMMITTED changes a visible row."""

    CLAIMED = "claimed"
    ALREADY_CLAIMED = "already_claimed"
    STAGED = "staged"
    COMMITTED = "committed"
    STALE_GENERATION = "stale_generation"
    UNCLAIMED_GENERATION = "unclaimed_generation"
    ALREADY_COMMITTED = "already_committed"
    OUTSIDE_SEALED_ROSTER = "outside_sealed_roster"
    DIGEST_MISMATCH = "digest_mismatch"

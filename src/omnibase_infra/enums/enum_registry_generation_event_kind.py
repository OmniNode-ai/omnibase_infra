# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The three events that move one announcer's registry generation (OMN-26842)."""

from __future__ import annotations

from enum import StrEnum


class EnumRegistryGenerationEventKind(StrEnum):
    """Claim a generation, announce one node in it, or close its roster."""

    CLAIM = "claim"
    ANNOUNCE = "announce"
    ROSTER_COMPLETE = "roster_complete"

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""EnumReadingSource (OMN-28648)."""

from __future__ import annotations

from enum import StrEnum


class EnumReadingSource(StrEnum):
    """One closed set of the protocol."""

    SYNC = "sync"
    DEADLINE = "deadline"
    LIVE = "live"

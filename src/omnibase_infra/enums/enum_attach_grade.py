# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""EnumAttachGrade (OMN-28648)."""

from __future__ import annotations

from enum import StrEnum


class EnumAttachGrade(StrEnum):
    """One closed set of the protocol."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"

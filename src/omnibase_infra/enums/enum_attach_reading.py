# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""EnumAttachReading (OMN-28648)."""

from __future__ import annotations

from enum import StrEnum


class EnumAttachReading(StrEnum):
    """One closed set of the protocol."""

    ANSWERED = "answered"
    NOT_AVAILABLE = "not_available"
    FAILED = "failed"

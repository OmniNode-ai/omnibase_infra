# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""EnumUnwrapLossVerdict (OMN-28674)."""

from __future__ import annotations

from enum import StrEnum


class EnumUnwrapLossVerdict(StrEnum):
    """One closed set of the protocol."""

    DOMAIN_FIELD_LOST = "domain_field_lost"
    UNKNOWN_FIELD_LOST = "unknown_field_lost"
    NOTHING_LOST = "nothing_lost"


__all__ = ["EnumUnwrapLossVerdict"]

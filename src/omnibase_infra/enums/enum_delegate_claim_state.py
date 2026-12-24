# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Whether a consumer claimed a delegate command, as far as the caller read (OMN-22211)."""

from __future__ import annotations

from enum import Enum, unique


@unique
class EnumDelegateClaimState(str, Enum):
    """The caller's reading of the command's claim when its wait ended."""

    CLAIMED = "claimed"
    """Evidence shows a consumer claimed the command."""

    NOT_CLAIMED = "not_claimed"
    """Evidence shows no consumer claimed the command."""

    UNREAD = "unread"
    """No evidence either way was read."""


__all__ = ["EnumDelegateClaimState"]

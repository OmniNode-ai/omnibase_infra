# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The verdict of one ephemeral runtime proof (OMN-27241)."""

from __future__ import annotations

from enum import StrEnum


class EnumEphemeralRuntimeVerdict(StrEnum):
    """PASS only when it started, was proven up, was torn down and left no residue."""

    PASS = "pass"
    FAIL = "fail"


__all__ = ["EnumEphemeralRuntimeVerdict"]

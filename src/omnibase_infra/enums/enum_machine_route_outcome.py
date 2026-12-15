# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Outcomes of routing a call to one of the caller's other machines."""

from __future__ import annotations

from enum import Enum


class EnumMachineRouteOutcome(str, Enum):
    """``TARGET_UNAVAILABLE`` covers offline, never-attached and other-user targets alike."""

    ROUTED = "ROUTED"
    TARGET_UNAVAILABLE = "TARGET_UNAVAILABLE"
    CALLER_NOT_ATTACHED = "CALLER_NOT_ATTACHED"


__all__ = ["EnumMachineRouteOutcome"]

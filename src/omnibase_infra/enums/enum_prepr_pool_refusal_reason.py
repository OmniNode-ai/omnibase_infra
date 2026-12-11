# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Reasons the pre-merge proof pool refuses a target (OMN-27241)."""

from enum import Enum, unique


@unique
class EnumPreprPoolRefusalReason(str, Enum):
    """Why a proof target is refused before anything is leased.

    Values:
        STABLE_TARGET: the target names a lab stable lane, which runs only
            promoted releases and never takes a pull request proof.
    """

    STABLE_TARGET = "stable_target"

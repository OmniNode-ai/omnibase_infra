# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the dev lane does with an incoming build's merge sequence vector (OMN-27318)."""

from enum import StrEnum


class EnumDevBuildJoinVerdict(StrEnum):
    """Deploy as is, rebuild at the join, or refuse a dominated build."""

    DEPLOY = "deploy"
    REBUILD_AT_JOIN = "rebuild_at_join"
    REFUSE_DOMINATED = "refuse_dominated"

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result model for the lab-pass gate token compute node."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelLabPassGateTokenResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    token: Literal[
        "PASS",
        "PENDING",
        "ABSENT",
        "INDETERMINATE",
        "FAIL",
        "UNREADABLE",
        "ANY_OF_UNMET",
        "TIMED_OUT",
    ]
    lane_tokens: dict[str, str]

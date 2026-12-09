# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A host judgement: why it is busy and where its slot goes (OMN-19998)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelPreprPoolJudgement(BaseModel):
    """Why a host is busy (no reasons: it may take the run), and where its slot goes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reasons: tuple[str, ...] = ()
    port_offset: int = 0
    positive_control: str = ""

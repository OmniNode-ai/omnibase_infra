# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The grade of one C28 bus lane read (OMN-28024)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelC28LaneGrade(BaseModel):
    """Pass when every taken clause held, fail with the clauses that did not, indeterminate when unread."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: Literal["pass", "fail", "indeterminate"]
    reasons: tuple[str, ...]
    evidence_items: tuple[str, ...]
    observed_at: datetime

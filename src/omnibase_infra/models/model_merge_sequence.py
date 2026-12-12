# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The newest merge sequence of one repository (OMN-27318)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelMergeSequence(BaseModel):
    """The newest merge sequence of one repository."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str = Field(min_length=1)
    sequence: int = Field(ge=0)

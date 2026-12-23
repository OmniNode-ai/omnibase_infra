# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the C28 bus lane access read of one lane, plus its read status (OMN-28024)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.typed_dict_c28_lane import (
    TypedDictC28LaneBoot,
    TypedDictC28LaneCursor,
    TypedDictC28LaneKinds,
)


class ModelC28LaneObservation(BaseModel):
    """Keep the wire evidence intact, including unknown exposure metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    read_ok: bool
    read_error: str = ""
    observed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    kinds: TypedDictC28LaneKinds = Field(default_factory=TypedDictC28LaneKinds)
    cursor: TypedDictC28LaneCursor = Field(default_factory=TypedDictC28LaneCursor)
    boot: TypedDictC28LaneBoot = Field(default_factory=TypedDictC28LaneBoot)

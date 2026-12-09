# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool member as the judgement reads it (OMN-19998)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelPreprPoolMember(BaseModel):
    """The parts of a pool member the judgement reads (from the driver's ``PoolHost``)."""

    model_config = ConfigDict(frozen=True, extra="ignore", from_attributes=True)

    kind: str
    ports: tuple[int, ...]
    compose_project: str
    positive_control: str

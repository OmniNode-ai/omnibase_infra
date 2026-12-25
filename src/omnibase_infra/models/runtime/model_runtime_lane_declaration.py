# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One deployment file that declares a runtime lane (OMN-26460)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelRuntimeLaneDeclaration(BaseModel):
    """A lane, and the deployment file that sets ``ONEX_RUNTIME_LANE`` to it."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    lane: str = Field(min_length=1, description="A registered runtime lane.")
    source: str = Field(
        min_length=1,
        description=(
            "The deployment file that declares the lane: a repository-relative "
            "path, or '<repo>:<path>' for a file of another repository."
        ),
    )


__all__ = ["ModelRuntimeLaneDeclaration"]

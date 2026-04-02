# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""PR reference model for pattern ingestion orchestrator."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelPRReference(BaseModel):
    """Reference to a GitHub PR for intelligence extraction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repository: str = Field(..., description="GitHub repository (owner/repo)")
    pr_number: int = Field(..., description="PR number")


__all__ = ["ModelPRReference"]

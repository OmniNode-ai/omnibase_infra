# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result model for knowledge capture effect node."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelKnowledgeCaptureResult(BaseModel):
    """Output from knowledge capture operations.

    Contains the database entry ID, quality metrics, and pattern links
    produced by the capture handler.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["success", "error"] = Field(..., description="Operation status")
    message: str = Field(
        default="",
        description="Human-readable status message",
    )

    capture_type: str = Field(
        ...,
        description="Type of capture performed (debug_log, pr_ticket, velocity)",
    )

    entry_id: str | None = Field(
        default=None,
        description="Database entry ID for the captured artifact",
    )

    quality_score: float = Field(
        default=0.0,
        description="Computed quality score for the captured artifact (0.0-1.0)",
        ge=0.0,
        le=1.0,
    )

    # NOTE: OMN-7032 - shape varies by capture_type
    quality_metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Detailed quality breakdown (completeness, context richness, etc.)",
    )

    # NOTE: OMN-7032 - heterogeneous pattern link dicts
    pattern_links: tuple[dict[str, Any], ...] = Field(
        default_factory=tuple,
        description="Intelligence pattern links created during capture",
    )

    processing_time_ms: float = Field(
        default=0.0,
        description="Total processing time in milliseconds",
    )

    # NOTE: OMN-7032 - heterogeneous event dicts
    events: tuple[dict[str, Any], ...] = Field(
        default_factory=tuple,
        description="Events emitted during capture (for downstream consumers)",
    )


__all__ = ["ModelKnowledgeCaptureResult"]

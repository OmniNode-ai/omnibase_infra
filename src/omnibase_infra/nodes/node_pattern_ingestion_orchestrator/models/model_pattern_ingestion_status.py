# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Status model for pattern ingestion orchestrator."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelPatternIngestionStatus(BaseModel):
    """Output status from pattern ingestion orchestrator.

    Contains aggregated metrics from repository scanning, pattern
    extraction, quality scoring, and PR intelligence extraction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["success", "partial", "error"] = Field(
        ..., description="Workflow status"
    )
    message: str = Field(default="", description="Human-readable status message")

    # Repository ingestion metrics
    repos_processed: int = Field(default=0, description="Repositories processed")
    repos_failed: int = Field(default=0, description="Repositories that failed")
    files_processed: int = Field(default=0, description="Total files scanned")
    patterns_found: int = Field(default=0, description="Total patterns extracted")
    patterns_inserted: int = Field(default=0, description="New patterns inserted")
    patterns_updated: int = Field(default=0, description="Existing patterns updated")
    patterns_skipped: int = Field(
        default=0, description="Patterns skipped (below quality threshold)"
    )

    # PR intelligence metrics
    prs_analyzed: int = Field(default=0, description="PRs analyzed")
    prs_failed: int = Field(default=0, description="PRs that failed analysis")
    mentions_extracted: int = Field(
        default=0, description="Pattern mentions extracted from PRs"
    )
    mentions_stored: int = Field(
        default=0, description="Pattern mentions stored in database"
    )

    # Performance
    total_errors: int = Field(default=0, description="Total errors encountered")
    processing_time_ms: float = Field(
        default=0.0, description="Total processing time in milliseconds"
    )

    # Per-repo breakdown
    repo_metrics: dict[str, Any] = Field(  # NOTE: OMN-7032 - per-repo metrics
        default_factory=dict,
        description="Per-repository ingestion metrics",
    )

    events: tuple[dict[str, Any], ...] = Field(  # NOTE: OMN-7032 - event dicts
        default_factory=tuple,
        description="Events emitted during orchestration",
    )


__all__ = ["ModelPatternIngestionStatus"]

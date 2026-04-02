# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Command model for pattern ingestion orchestrator."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.nodes.node_pattern_ingestion_orchestrator.models.model_pr_reference import (
    ModelPRReference,
)


class ModelPatternIngestionCommand(BaseModel):
    """Input command for pattern ingestion orchestrator.

    Specifies repositories to scan, quality thresholds, and optional
    PR list for intelligence extraction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str = Field(
        ...,
        description=(
            "Operation: ingestion.ingest_repositories, "
            "ingestion.analyze_prs, or ingestion.ingest_combined"
        ),
    )

    repositories: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Repository paths to scan for pattern extraction",
    )

    prs: tuple[ModelPRReference, ...] = Field(
        default_factory=tuple,
        description="PRs to analyze for pattern intelligence",
    )

    min_quality: float = Field(
        default=0.6,
        description="Minimum quality score to include a pattern (0.0-1.0)",
        ge=0.0,
        le=1.0,
    )

    min_confidence: float = Field(
        default=0.5,
        description="Minimum confidence for PR pattern mentions (0.0-1.0)",
        ge=0.0,
        le=1.0,
    )

    batch_size: int = Field(
        default=50,
        description="Number of patterns to insert per database batch",
        gt=0,
    )

    max_concurrent: int = Field(
        default=4,
        description="Maximum concurrent repository/PR processing tasks",
        gt=0,
    )

    recursive: bool = Field(
        default=True,
        description="Whether to scan subdirectories recursively",
    )

    file_pattern: str = Field(
        default="*.py",
        description="File glob pattern to match for extraction",
    )

    # NOTE: OMN-7032 - caller-supplied tracing context
    metadata: dict[str, Any] = Field(  # ONEX_EXCLUDE: dict_str_any
        default_factory=dict,
        description="Additional metadata for the ingestion run",
    )


__all__ = ["ModelPatternIngestionCommand"]

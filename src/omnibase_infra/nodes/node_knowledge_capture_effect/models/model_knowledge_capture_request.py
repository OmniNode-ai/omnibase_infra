# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request model for knowledge capture effect node."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelKnowledgeCaptureRequest(BaseModel):
    """Input for knowledge capture operations.

    Supports three capture types ported from the archive knowledge pipeline:
    - debug_log: Error/debug event capture with causality chain
    - pr_ticket: PR and ticket intelligence extraction
    - velocity: Development velocity metric tracking
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str = Field(
        ...,
        description=(
            "Capture operation: knowledge.capture_debug_log, "
            "knowledge.capture_pr_ticket, or knowledge.capture_velocity"
        ),
    )

    capture_type: Literal["debug_log", "pr_ticket", "velocity"] = Field(
        ...,
        description="Type of knowledge artifact to capture",
    )

    session_id: UUID = Field(
        ...,
        description="Claude Code session identifier",
    )

    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation context identifier",
    )

    # Debug log fields
    event_type: str | None = Field(
        default=None,
        description="Type of debug event (for debug_log capture)",
    )
    tool_name: str | None = Field(
        default=None,
        description="Tool that encountered the error (for debug_log capture)",
    )
    # NOTE: OMN-7032 - raw error payload varies by source
    error_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Error context data (for debug_log capture)",
    )
    causality_chain: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Chain of events leading to error (for debug_log capture)",
    )

    # PR/ticket fields
    repository: str | None = Field(
        default=None,
        description="GitHub repository owner/repo (for pr_ticket capture)",
    )
    pr_number: int | None = Field(
        default=None,
        description="PR number (for pr_ticket capture)",
    )
    work_ticket_id: str | None = Field(
        default=None,
        description="Linear/issue tracker ticket ID",
    )

    # Velocity fields
    task_type: str | None = Field(
        default=None,
        description="Development task type (for velocity capture)",
    )
    task_description: str | None = Field(
        default=None,
        description="Task description (for velocity capture)",
    )
    task_complexity: str = Field(
        default="moderate",
        description="Task complexity level (for velocity capture)",
    )

    # Shared fields
    quality_hint: float = Field(
        default=0.5,
        description="Quality hint for scoring (0.0-1.0)",
        ge=0.0,
        le=1.0,
    )
    # NOTE: OMN-7032 - caller-supplied tracing context
    metadata: dict[str, Any] = Field(  # ONEX_EXCLUDE: dict_str_any
        default_factory=dict,
        description="Additional metadata for the capture operation",
    )


__all__ = ["ModelKnowledgeCaptureRequest"]

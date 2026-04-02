# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result model for AI workflow effect node.

Ported from archive: omnibase_5/nodes/node_ai_orchestrator/models/model_ai_workflow_result.py
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelAiWorkflowResult(BaseModel):
    """Output from AI workflow effect operations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["success", "error"] = Field(..., description="Workflow status")
    message: str = Field(default="", description="Human-readable status message")

    workflow_id: UUID = Field(..., description="Workflow identifier")
    workflow_type: str = Field(..., description="Workflow type that was executed")

    result: dict[str, Any] = Field(  # NOTE: OMN-7032 - shape varies by workflow_type
        default_factory=dict,
        description="Workflow execution output data",
    )

    # NOTE: OMN-7032 - processing_time, tokens, cost etc.
    metrics: dict[str, Any] = Field(
        default_factory=dict,
        description="Execution metrics (processing_time, tokens, cost)",
    )

    # NOTE: OMN-7032 - heterogeneous event dicts
    events: tuple[dict[str, Any], ...] = Field(
        default_factory=tuple,
        description="Events emitted during workflow execution",
    )


__all__ = ["ModelAiWorkflowResult"]

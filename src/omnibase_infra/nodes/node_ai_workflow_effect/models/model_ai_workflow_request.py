# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request model for AI workflow effect node.

Ported from archive: omnibase_5/nodes/node_ai_orchestrator/models/model_ai_workflow_request.py
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelAiWorkflowRequest(BaseModel):
    """Input for AI workflow effect operations.

    Specifies the workflow type, data payload, and optional routing
    preferences for LLM model selection.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: str = Field(
        ...,
        description=(
            "Operation: workflow.execute, workflow.document_regeneration, "
            "workflow.code_analysis, workflow.pr_creation, or workflow.multi_agent"
        ),
    )

    workflow_id: UUID = Field(..., description="Unique identifier for the workflow")

    workflow_type: str = Field(
        ...,
        description=(
            "Workflow type: document_regeneration, code_analysis, "
            "pr_creation, or multi_agent"
        ),
    )

    # NOTE: OMN-7032 - shape varies by workflow_type
    workflow_data: dict[str, Any] = Field(
        ...,
        description=(
            "Workflow-specific data. For multi_agent: tasks array with "
            "type/title/description, pool_strategy, max_agents."
        ),
    )

    # NOTE: OMN-7032 - routing hints from callers
    routing_preferences: dict[str, Any] | None = Field(
        default=None,
        description="LLM routing preferences (cost, accuracy, latency tradeoffs)",
    )

    # NOTE: OMN-7032 - caller-supplied tracing context
    metadata: dict[str, Any] = Field(  # ONEX_EXCLUDE: dict_str_any
        default_factory=dict,
        description="Additional metadata for the workflow execution",
    )


__all__ = ["ModelAiWorkflowRequest"]

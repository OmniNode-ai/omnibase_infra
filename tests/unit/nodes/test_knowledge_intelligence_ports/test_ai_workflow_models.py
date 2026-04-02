# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for AI workflow effect models."""

from __future__ import annotations

from uuid import UUID

import pytest

from omnibase_infra.nodes.node_ai_workflow_effect.models.enum_workflow_status import (
    EnumWorkflowStatus,
)
from omnibase_infra.nodes.node_ai_workflow_effect.models.enum_workflow_type import (
    EnumWorkflowType,
)
from omnibase_infra.nodes.node_ai_workflow_effect.models.model_ai_workflow_request import (
    ModelAiWorkflowRequest,
)
from omnibase_infra.nodes.node_ai_workflow_effect.models.model_ai_workflow_result import (
    ModelAiWorkflowResult,
)


@pytest.mark.unit
class TestEnumWorkflowType:
    """Tests for EnumWorkflowType."""

    def test_values(self) -> None:
        assert EnumWorkflowType.DOCUMENT_REGENERATION.value == "document_regeneration"
        assert EnumWorkflowType.CODE_ANALYSIS.value == "code_analysis"
        assert EnumWorkflowType.PR_CREATION.value == "pr_creation"
        assert EnumWorkflowType.MULTI_AGENT.value == "multi_agent"


@pytest.mark.unit
class TestEnumWorkflowStatus:
    """Tests for EnumWorkflowStatus."""

    def test_values(self) -> None:
        assert EnumWorkflowStatus.PENDING.value == "pending"
        assert EnumWorkflowStatus.RUNNING.value == "running"
        assert EnumWorkflowStatus.COMPLETED.value == "completed"
        assert EnumWorkflowStatus.FAILED.value == "failed"
        assert EnumWorkflowStatus.CANCELLED.value == "cancelled"


@pytest.mark.unit
class TestModelAiWorkflowRequest:
    """Tests for ModelAiWorkflowRequest."""

    def test_basic_request(self) -> None:
        req = ModelAiWorkflowRequest(
            operation="workflow.execute",
            workflow_id=UUID("00000000-0000-0000-0000-000000000001"),
            workflow_type="code_analysis",
            workflow_data={"paths": ["/src/"]},
        )
        assert req.workflow_id == UUID("00000000-0000-0000-0000-000000000001")
        assert req.workflow_type == "code_analysis"
        assert req.routing_preferences is None

    def test_multi_agent_request(self) -> None:
        req = ModelAiWorkflowRequest(
            operation="workflow.multi_agent",
            workflow_id=UUID("00000000-0000-0000-0000-000000000002"),
            workflow_type="multi_agent",
            workflow_data={
                "tasks": [
                    {
                        "type": "test",
                        "title": "Run tests",
                        "description": "Run unit tests",
                    },
                ],
                "pool_strategy": "dynamic",
                "max_agents": 8,
            },
            routing_preferences={"prefer_cost": True},
        )
        assert len(req.workflow_data["tasks"]) == 1
        assert req.routing_preferences is not None

    def test_frozen(self) -> None:
        req = ModelAiWorkflowRequest(
            operation="workflow.execute",
            workflow_id=UUID("00000000-0000-0000-0000-000000000003"),
            workflow_type="pr_creation",
            workflow_data={},
        )
        with pytest.raises(Exception):
            req.workflow_id = "other"  # type: ignore[misc]


@pytest.mark.unit
class TestModelAiWorkflowResult:
    """Tests for ModelAiWorkflowResult."""

    def test_success_result(self) -> None:
        result = ModelAiWorkflowResult(
            status="success",
            message="Workflow completed",
            workflow_id=UUID("00000000-0000-0000-0000-000000000001"),
            workflow_type="code_analysis",
            result={"action": "code_analysis", "files_analyzed": 10},
            metrics={"processing_time_ms": 500.0},
        )
        assert result.status == "success"
        assert result.workflow_id == UUID("00000000-0000-0000-0000-000000000001")
        assert result.result["files_analyzed"] == 10

    def test_defaults(self) -> None:
        result = ModelAiWorkflowResult(
            status="success",
            workflow_id=UUID("00000000-0000-0000-0000-000000000002"),
            workflow_type="pr_creation",
        )
        assert result.result == {}
        assert result.metrics == {}
        assert result.events == ()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Workflow type enum for AI workflow operations.

Ported from archive: omnibase_5/nodes/node_ai_orchestrator/models/enum_workflow_type.py
"""

from enum import Enum


class EnumWorkflowType(str, Enum):
    """Supported workflow types for AI operations."""

    DOCUMENT_REGENERATION = "document_regeneration"
    CODE_ANALYSIS = "code_analysis"
    PR_CREATION = "pr_creation"
    MULTI_AGENT = "multi_agent"


__all__ = ["EnumWorkflowType"]

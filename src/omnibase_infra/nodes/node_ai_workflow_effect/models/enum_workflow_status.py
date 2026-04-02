# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Workflow status enum for AI workflow operations.

Ported from archive: omnibase_5/nodes/node_ai_orchestrator/models/enum_workflow_status.py
"""

from enum import Enum


class EnumWorkflowStatus(str, Enum):
    """Status values for AI workflow execution."""

    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


__all__ = ["EnumWorkflowStatus"]

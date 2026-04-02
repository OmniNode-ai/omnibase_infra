# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Response model for model router compute node.

Ported from archive: omninode_bridge/nodes/model_router_compute/models/model_response.py
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.nodes.node_model_router_compute.models.model_routing_metrics import (
    ModelRoutingMetrics,
)


class ModelRouterResponse(BaseModel):
    """Output from model router compute operations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["success", "error"] = Field(..., description="Operation status")
    message: str = Field(default="", description="Human-readable status message")

    routing_metrics: ModelRoutingMetrics | None = Field(
        default=None, description="Routing decision metadata"
    )

    # NOTE: OMN-7032 - shape varies by operation
    computed_result: dict[str, Any] | None = Field(
        default=None, description="Computed routing data"
    )

    computation_time_ms: float = Field(
        default=0.0, description="Computation time in milliseconds"
    )


__all__ = ["ModelRouterResponse"]

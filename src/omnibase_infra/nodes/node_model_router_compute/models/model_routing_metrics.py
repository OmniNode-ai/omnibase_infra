# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Routing metrics model for model router compute node."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelRoutingMetrics(BaseModel):
    """Routing decision metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detected_intent: str = Field(..., description="Detected intent type")
    selected_endpoint: str = Field(..., description="Selected model endpoint URL")
    selected_model: str = Field(..., description="Selected model name")
    confidence: float = Field(
        ..., description="Routing confidence (0.0-1.0)", ge=0.0, le=1.0
    )
    used_intent_default: bool = Field(
        default=False,
        description=(
            "Whether CHAT endpoint was selected as intent-level default "
            "(true when intent is unrecognized/unknown)."
        ),
    )
    has_endpoint_fallback: bool = Field(
        default=False,
        description=(
            "Whether the selected endpoint has a fallback URL configured "
            "for failure recovery."
        ),
    )
    routing_latency_ms: float = Field(
        default=0.0, description="Routing decision latency in milliseconds"
    )


__all__ = ["ModelRoutingMetrics"]

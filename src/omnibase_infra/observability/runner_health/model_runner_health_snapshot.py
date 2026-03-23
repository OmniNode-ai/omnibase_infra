# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runner health snapshot model.

Represents a point-in-time snapshot of all runner health statuses,
designed for emission as a Kafka event.

Ticket: OMN-6011
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.observability.runner_health.model_runner_status import (
    ModelRunnerStatus,
)


class ModelRunnerHealthSnapshot(BaseModel):
    """Point-in-time health snapshot of all self-hosted runners.

    Attributes:
        correlation_id: Trace correlation ID.
        collected_at: When the snapshot was collected.
        runners: Per-runner status tuple.
        total_runners: Expected runner count.
        healthy_count: Runners in HEALTHY state.
        degraded_count: Runners NOT in HEALTHY state.
        host: CI host address.
        host_disk_percent: Host disk usage percentage.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    correlation_id: UUID = Field(..., description="Trace correlation ID")
    collected_at: datetime = Field(..., description="When the snapshot was collected")
    runners: tuple[ModelRunnerStatus, ...] = Field(
        default_factory=tuple, description="Per-runner status"
    )
    total_runners: int = Field(..., description="Expected runner count", ge=0)
    healthy_count: int = Field(..., description="Runners in HEALTHY state", ge=0)
    degraded_count: int = Field(..., description="Runners NOT in HEALTHY state", ge=0)
    host: str = Field(..., description="CI host address")
    host_disk_percent: float = Field(
        default=0.0, description="Host disk usage percentage"
    )


__all__: list[str] = ["ModelRunnerHealthSnapshot"]

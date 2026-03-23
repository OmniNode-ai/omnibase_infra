# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runner status model.

Represents the health state of a single GitHub Actions self-hosted runner,
combining GitHub API status with Docker container inspection.

Ticket: OMN-6011
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.observability.runner_health.enum_runner_health_state import (
    EnumRunnerHealthState,
)


class ModelRunnerStatus(BaseModel):
    """Health status of a single self-hosted runner.

    Combines GitHub API runner status with Docker container health
    inspection to produce a computed ``state``.

    Attributes:
        name: Runner container/registration name.
        github_status: GitHub API status (online/offline).
        github_busy: Whether runner is currently executing a job.
        docker_status: Docker container health status.
        docker_uptime: Docker ps status string.
        state: Computed health state.
        error: Error detail if degraded.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    name: str = Field(..., description="Runner container/registration name")
    github_status: str = Field(..., description="GitHub API status: online/offline")
    github_busy: bool = Field(..., description="Whether runner is executing a job")
    docker_status: str = Field(..., description="Docker container health status")
    docker_uptime: str = Field(default="", description="Docker ps status string")
    state: EnumRunnerHealthState = Field(..., description="Computed health state")
    error: str = Field(default="", description="Error detail if degraded")


__all__: list[str] = ["ModelRunnerStatus"]

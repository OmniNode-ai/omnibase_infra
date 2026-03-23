# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runner health alert model for Slack webhook integration.

Generates actionable Slack messages when runners are degraded,
following the same pattern as ``ModelWiringHealthAlert``.

Ticket: OMN-6011
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.observability.runner_health.enum_runner_health_state import (
    EnumRunnerHealthState,
)
from omnibase_infra.observability.runner_health.model_runner_status import (
    ModelRunnerStatus,
)


class ModelRunnerHealthAlert(BaseModel):
    """Alert payload for runner health degradation.

    Contains all information needed to generate an actionable Slack alert
    when one or more runners are in a degraded state.

    Attributes:
        correlation_id: Trace correlation ID.
        alert_type: Literal identifier for alert routing.
        degraded_runners: Runners in degraded state.
        total_runners: Expected runner count.
        healthy_count: Healthy runner count.
        host: CI host address.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    correlation_id: UUID = Field(..., description="Trace correlation ID")
    alert_type: Literal["runner_health_degraded"] = Field(
        default="runner_health_degraded"
    )
    degraded_runners: tuple[ModelRunnerStatus, ...] = Field(
        default_factory=tuple, description="Runners in degraded state"
    )
    total_runners: int = Field(..., description="Expected runner count")
    healthy_count: int = Field(..., description="Healthy runner count")
    host: str = Field(..., description="CI host address")

    def to_slack_message(self) -> str:
        """Format alert as a human-readable Slack message string.

        Returns:
            Formatted string with degraded runner details.
        """
        lines = [
            f":warning: *Runner Health Degraded* "
            f"-- {self.healthy_count}/{self.total_runners} healthy "
            f"on `{self.host}`",
            "",
        ]
        for r in self.degraded_runners:
            state_emoji = {
                EnumRunnerHealthState.GITHUB_OFFLINE: ":red_circle:",
                EnumRunnerHealthState.CRASH_LOOPING: ":rotating_light:",
                EnumRunnerHealthState.DOCKER_UNHEALTHY: ":warning:",
                EnumRunnerHealthState.STALE_REGISTRATION: ":ghost:",
                EnumRunnerHealthState.MISSING: ":question:",
            }.get(r.state, ":x:")
            detail = f" -- {r.error}" if r.error else ""
            lines.append(
                f"{state_emoji} `{r.name}`: {r.state.value} "
                f"(GitHub: {r.github_status}, Docker: {r.docker_status}){detail}"
            )
        return "\n".join(lines)


__all__: list[str] = ["ModelRunnerHealthAlert"]

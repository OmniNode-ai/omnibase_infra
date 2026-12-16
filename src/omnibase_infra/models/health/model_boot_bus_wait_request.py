# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What a failed boot reports to the bus wait handler — OMN-27556."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field


class ModelBootBusWaitRequest(BaseModel):
    """The cause of a failed boot and where the bus is expected."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    cause: str = Field(default="", description="Sanitized cause of the failing exit.")
    bootstrap_servers: str = Field(
        default="",
        description="Comma separated bootstrap servers; the first is probed.",
    )
    first_delay_seconds: float = Field(
        default=2.0, gt=0, description="First backoff step; each step doubles."
    )
    max_delay_seconds: float = Field(
        default=60.0, gt=0, description="Largest backoff step."
    )
    connect_timeout_seconds: float = Field(
        default=3.0, gt=0, description="Timeout of one reachability probe."
    )

    @classmethod
    def from_env(cls, cause: str, env: Mapping[str, str]) -> ModelBootBusWaitRequest:
        """The request for a boot that failed with ``cause`` under ``env``."""
        return cls(
            cause=cause, bootstrap_servers=env.get("KAFKA_BOOTSTRAP_SERVERS", "")
        )


__all__: list[str] = ["ModelBootBusWaitRequest"]

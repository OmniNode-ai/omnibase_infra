# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the recovery watch reads from the runtime event bus (OMN-18925)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelEventBusRecoveryState(BaseModel):
    """One reading of the bus outage and its recovery worker."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    closed: bool = Field(description="The bus is shutting down.")
    broker_lost: bool = Field(description="Kafka is lost and nothing stands in.")
    fallback_active: bool = Field(description="In-memory delivery is standing in.")
    lost_seconds: float = Field(description="Time since the broker was lost.")
    exit_after_seconds: float = Field(gt=0, description="The give-up bound.")
    worker_running: bool = Field(description="A reconnect worker is alive.")

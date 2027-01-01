# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the runtime does about a bus outage (OMN-18925)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelEventBusRecoveryVerdict(BaseModel):
    """Decision of the recovery watch."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    outage: bool = Field(default=False, description="The bus is in an outage.")
    start_worker: bool = Field(default=False, description="No worker is retrying.")
    exit_process: bool = Field(default=False, description="The bound has passed.")
    stalled: bool = Field(
        default=False,
        description="Liveness fails: nothing is retrying, or the bound has passed.",
    )

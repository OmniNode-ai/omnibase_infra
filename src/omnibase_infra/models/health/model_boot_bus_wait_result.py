# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the bus wait handler did for a failed boot — OMN-27556."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelBootBusWaitResult(BaseModel):
    """Whether the failure was a bus that did not answer, and how long it waited."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    bus_unreachable: bool = Field(
        ...,
        description="The cause says the bus did not answer; the boot is not counted.",
    )
    probes: int = Field(default=0, ge=0, description="Reachability probes made.")


__all__: list[str] = ["ModelBootBusWaitResult"]

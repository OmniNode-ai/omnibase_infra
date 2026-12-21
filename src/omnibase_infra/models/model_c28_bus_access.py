# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bounds of the C28 check's bus lane access (OMN-28024)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC28BusAccess(BaseModel):
    """How long each read of the bus access may take; the command may set any of them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    http_timeout_seconds: float = Field(
        default=30.0, gt=0, description="One GET of the consumer-flow exposure."
    )
    bus_call_timeout_seconds: float = Field(
        default=30.0, gt=0, description="One metadata, watermark, poll or flush call."
    )
    bus_range_read_seconds: float = Field(
        default=60.0,
        gt=0,
        description="Reading an offset range of the seam's dead-letter topic.",
    )
    bus_poll_milliseconds: int = Field(
        default=5000,
        gt=0,
        description="One poll of an offset-range read of the seam's dead-letter topic.",
    )
    dlq_poll_seconds: float = Field(
        default=5.0,
        gt=0,
        description="Pause between reads of the dead-letter topic while waiting.",
    )
    database_statement_timeout_ms: int = Field(
        default=100_000, gt=0, description="The live-groups query."
    )
    database_connect_timeout_seconds: int = Field(
        default=20, gt=0, description="Opening the analytics database connection."
    )

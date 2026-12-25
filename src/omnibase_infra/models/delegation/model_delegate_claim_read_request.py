# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""What to read to learn whether a consumer claimed a delegate command (OMN-22211)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ModelDelegateClaimReadRequest(BaseModel):
    """One send, named by its correlation id, and where its claim would show."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_path: Path = Field(
        ..., description="Delegate-skill contract that declares the claim topics."
    )
    correlation_id: UUID = Field(..., description="The id the send was published with.")
    broker: str = Field(..., min_length=1, description="Bus the send was published to.")
    sent_after: datetime = Field(
        ..., description="A time no later than the publish of the command."
    )


__all__ = ["ModelDelegateClaimReadRequest"]

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""What the bus showed about a delegate command's claim (OMN-22211)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums.enum_delegate_claim_state import EnumDelegateClaimState


class ModelDelegateClaimReadResult(BaseModel):
    """The claim state and the reading behind it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_state: EnumDelegateClaimState = Field(..., description="What was read.")
    evidence: str = Field(
        ...,
        min_length=1,
        description="The record found, the topics read, or why the read failed.",
    )


__all__ = ["ModelDelegateClaimReadResult"]

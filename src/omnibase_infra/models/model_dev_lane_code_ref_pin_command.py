# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A signed command that loads a named PR head into the dev deploy agent once (OMN-19998)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: The longest window a one-shot code-ref pin may hold.
CODE_REF_PIN_MAX_TTL_MINUTES = 240


class ModelDevLaneCodeRefPinCommand(BaseModel):
    """Rides the deploy command topic, told apart from a rebuild by ``command``.

    ``set`` names the branch, head, pull request and ticket and a time limit;
    ``release`` names none of them and returns the agent to its declared ref. Dev
    only: any other lane is refused when the record is validated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    command: Literal["code_ref_pin"]
    action: Literal["set", "release"]
    correlation_id: UUID
    requested_by: str
    runtime_lane: str
    branch: str = ""
    head: str = ""
    pr: int = Field(default=0, ge=0)
    ticket: str = ""
    ttl_minutes: int = Field(default=0, ge=0, le=CODE_REF_PIN_MAX_TTL_MINUTES)

    @model_validator(mode="after")
    def _dev_only_and_complete(self) -> ModelDevLaneCodeRefPinCommand:
        if self.runtime_lane != "dev":
            raise ValueError("a code-ref pin command is for the dev lane only")
        if self.action == "set" and not (
            self.branch
            and self.head
            and self.pr > 0
            and self.ticket
            and self.ttl_minutes > 0
        ):
            raise ValueError(
                "set needs branch, head, pr, ticket and a time limit in minutes"
            )
        return self

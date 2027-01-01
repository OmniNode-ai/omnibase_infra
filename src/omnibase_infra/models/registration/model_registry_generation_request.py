# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Input of the generation transition: a state and one event (OMN-26842)."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from omnibase_infra.models.registration.model_registry_generation_event import (
    ModelRegistryGenerationEvent,
)
from omnibase_infra.models.registration.model_registry_generation_state import (
    ModelRegistryGenerationState,
)


class ModelRegistryGenerationRequest(BaseModel):
    """One announcer's state and the next event addressed to it."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    state: ModelRegistryGenerationState
    event: ModelRegistryGenerationEvent

    @model_validator(mode="after")
    def _same_announcer(self) -> Self:
        if self.state.announcer_id != self.event.announcer_id:
            raise ValueError("event and state name different announcers")
        return self

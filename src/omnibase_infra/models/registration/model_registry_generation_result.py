# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Output of the generation transition (OMN-26842)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_registry_generation_outcome import (
    EnumRegistryGenerationOutcome,
)
from omnibase_infra.models.registration.model_registry_generation_state import (
    ModelRegistryGenerationState,
)


class ModelRegistryGenerationResult(BaseModel):
    """The next state and what the event did."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    state: ModelRegistryGenerationState
    outcome: EnumRegistryGenerationOutcome

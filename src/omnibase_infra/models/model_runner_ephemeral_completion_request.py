# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to tell which throwaway runners have finished their job (OMN-28147)."""

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.model_runner_container_observation import (
    ModelRunnerContainerObservation,
)


class ModelRunnerEphemeralCompletionRequest(BaseModel):
    """The awaited runners and what was read of their containers.

    A runner with no observation was not read and stays pending.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    runner_names: tuple[str, ...] = Field(min_length=1)
    observations: tuple[ModelRunnerContainerObservation, ...] = ()

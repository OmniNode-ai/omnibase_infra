# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to read which throwaway runners have finished their job (OMN-28147)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerEphemeralCompletionRequest(BaseModel):
    """The runner host and the containers, named as their runners are."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.@-]*$")
    runner_names: tuple[str, ...] = Field(min_length=1)
    ssh_timeout_seconds: int = Field(default=60, gt=0)

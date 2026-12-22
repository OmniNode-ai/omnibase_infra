# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One runner container as read on its host (OMN-28147)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerContainerObservation(BaseModel):
    """What ``docker inspect`` and ``docker logs`` said about one container."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    runner_name: str = Field(min_length=1)
    status: str = Field(min_length=1)
    exit_code: int
    finished_line_count: int = Field(ge=0)

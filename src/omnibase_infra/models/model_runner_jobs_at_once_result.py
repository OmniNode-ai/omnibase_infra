# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The number of runners a deploy stands up on a declared host, and where it was read (OMN-26093)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerJobsAtOnceResult(BaseModel):
    """``declared`` runner services in the fleet config, of which ``count`` are to run.

    ``store_key`` names the settings store value ``count`` came from, and is empty when the pool takes its count from
    the fleet config.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    declared: int = Field(ge=0)
    count: int = Field(ge=0)
    store_key: str = ""

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Rendered Compose document, TMPDIR fields only."""

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_runner_tmp_container import ModelRunnerTmpContainer
from omnibase_infra.models.model_runner_tmp_named_volume import (
    ModelRunnerTmpNamedVolume,
)


class ModelRunnerTmpCompose(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    services: dict[str, ModelRunnerTmpContainer]
    # OMN-28167: named volumes may be backed by host folders the engine does not create.
    volumes: dict[str, ModelRunnerTmpNamedVolume] = {}

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Rendered Compose top-level named volume entry."""

from pydantic import BaseModel, ConfigDict


class ModelRunnerTmpNamedVolume(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    driver_opts: dict[str, str] = {}

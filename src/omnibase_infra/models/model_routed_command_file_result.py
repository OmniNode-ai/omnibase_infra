# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the routed commands file operation found or wrote (OMN-26485)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_job_record import ModelJobRecord
from omnibase_infra.models.model_routed_command import ModelRoutedCommand


class ModelRoutedCommandFileResult(BaseModel):
    """``commands`` and ``job_records`` are filled by ``read`` only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    commands: tuple[ModelRoutedCommand, ...] = ()
    job_records: tuple[ModelJobRecord, ...] = ()

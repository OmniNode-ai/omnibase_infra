# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The open active-work items printed after a compaction (OMN-21090)."""

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_active_work_item import ModelActiveWorkItem


class ModelCompactionActiveWorkResult(BaseModel):
    """``compacted`` is False, with no items and an empty report, when the transcript holds no boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    compacted: bool
    items: tuple[ModelActiveWorkItem, ...]
    report: str

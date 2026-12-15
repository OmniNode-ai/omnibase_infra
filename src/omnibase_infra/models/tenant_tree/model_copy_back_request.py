# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request: copy these cloud runs back to the local runtime."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.tenant_tree.model_copy_back_setting import (
    ModelCopyBackSetting,
)


class ModelCopyBackRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    setting: ModelCopyBackSetting
    run_ids: tuple[UUID, ...]

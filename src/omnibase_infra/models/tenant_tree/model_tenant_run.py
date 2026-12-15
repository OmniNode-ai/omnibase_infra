# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A run reported by a connected machine, owned by one subtenant."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict


class ModelTenantRun(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    run_id: UUID
    subtenant_id: UUID
    machine_id: UUID

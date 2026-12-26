# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A claim, node announcement or roster commit of one announcer (OMN-26842)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.enums.enum_registry_generation_event_kind import (
    EnumRegistryGenerationEventKind,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)


class ModelRegistryGenerationEvent(BaseModel):
    """One event of the generation protocol; the required fields follow ``kind``."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    kind: EnumRegistryGenerationEventKind
    announcer_id: UUID = Field(description="Announcing runtime id")
    boot_id: UUID | None = Field(default=None, description="CLAIM: the boot")
    generation: int | None = Field(
        default=None, ge=1, description="ANNOUNCE and ROSTER_COMPLETE: claimed number"
    )
    row: ModelRegistryMcpRowView | None = Field(
        default=None, description="ANNOUNCE: the node's row"
    )
    roster_digest: str = Field(
        default="", description="ROSTER_COMPLETE: digest_of the announced rows"
    )

    @model_validator(mode="after")
    def _fields_follow_kind(self) -> Self:
        kinds = EnumRegistryGenerationEventKind
        if self.kind is kinds.CLAIM:
            if self.boot_id is None:
                raise ValueError("claim requires boot_id")
            return self
        if self.generation is None:
            raise ValueError(f"{self.kind.value} requires generation")
        if self.kind is kinds.ANNOUNCE:
            if self.row is None:
                raise ValueError("announce requires row")
            if self.row.announcer_id != self.announcer_id:
                raise ValueError("row belongs to another announcer")
        elif not self.roster_digest:
            raise ValueError("roster_complete requires roster_digest")
        return self

    @staticmethod
    def digest_of(rows: Iterable[ModelRegistryMcpRowView]) -> str:
        """sha256 over each node id and its mcp_enabled, ordered by node id."""
        entries = sorted((str(r.node_id), r.mcp_enabled) for r in rows)
        return hashlib.sha256(json.dumps(entries).encode()).hexdigest()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One operation on the routed commands file of a deploy-agent instance (OMN-26485)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue


class ModelRoutedCommandFileRequest(BaseModel):
    """``record`` reads ``payload`` and ``now``; ``prune`` reads ``keep``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation: Literal["record", "read", "prune"]
    state_dir: Path
    commands_file: Path
    instance: str
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    now: AwareDatetime | None = None
    keep: tuple[UUID, ...] = ()

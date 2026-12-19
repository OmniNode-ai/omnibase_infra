# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Local installer request to retire one declared host unit on one registry host."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelHostUnitRetireRequest(BaseModel):
    """OMN-24239: ``unit`` is a unit stem (``onex-nightly-sweep``); its ``.service`` and ``.timer`` are retired together."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal["host.unit.retire"] = "host.unit.retire"
    host: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
    unit: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    manifest: Path
    retired: Path
    dry_run: bool = False

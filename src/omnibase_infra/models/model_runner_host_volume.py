# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One volume of a lab host and what may be written to it (OMN-28173)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums.enum_host_volume_kind import EnumHostVolumeKind
from omnibase_infra.enums.enum_host_volume_writer import EnumHostVolumeWriter


class ModelRunnerHostVolume(BaseModel):
    """A volume by its mount: its kind, the mark no writer is installed past, and the writers it may hold."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mount: str = Field(pattern=r"^/")
    kind: EnumHostVolumeKind
    page_percent: int = Field(default=85, ge=1, le=99)
    writers: tuple[EnumHostVolumeWriter, ...] = ()


__all__ = ["ModelRunnerHostVolume"]

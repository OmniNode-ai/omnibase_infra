# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelMalformedEntry (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_reading_source import EnumReadingSource


class ModelMalformedEntry(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: EnumReadingSource
    index: int
    identity: str | None
    detail: str

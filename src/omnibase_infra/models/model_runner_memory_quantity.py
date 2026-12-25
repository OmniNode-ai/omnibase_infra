# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-28045: a memory quantity written ``<n>Mi`` or ``<n>Gi``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

_UNITS = {"Mi": 1 << 20, "Gi": 1 << 30}


class ModelRunnerMemoryQuantity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    memory: str = Field(pattern=r"^[1-9][0-9]*(Mi|Gi)$")

    @property
    def bytes(self) -> int:
        return int(self.memory[:-2]) * _UNITS[self.memory[-2:]]

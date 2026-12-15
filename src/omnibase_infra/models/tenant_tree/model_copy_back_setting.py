# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Copy-back setting; off unless the user opts in."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelCopyBackSetting(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    opt_in: bool = False

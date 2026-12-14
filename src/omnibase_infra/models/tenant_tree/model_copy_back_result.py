# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Result: the run ids copied back (empty unless opted in)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelCopyBackResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    copied_run_ids: tuple[str, ...] = ()

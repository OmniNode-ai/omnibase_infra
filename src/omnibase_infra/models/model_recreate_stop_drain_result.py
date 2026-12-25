# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shutdown drain bound the running runtime reads from the store (OMN-27109)."""

from pydantic import BaseModel, ConfigDict


class ModelRecreateStopDrainResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    drain_seconds: float | None

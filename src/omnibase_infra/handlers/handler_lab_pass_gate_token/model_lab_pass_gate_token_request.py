# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request model for the lab-pass gate token compute node."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .model_lab_pass_gate_lane_read import ModelLabPassGateLaneRead


class ModelLabPassGateTokenRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    lab_dev_lane: str
    any_of: tuple[ModelLabPassGateLaneRead, ...]
    all_of: tuple[ModelLabPassGateLaneRead, ...]
    exact_selection: bool
    timed_out: bool

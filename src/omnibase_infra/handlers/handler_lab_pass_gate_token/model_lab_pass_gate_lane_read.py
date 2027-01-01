# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lane read model of the lab-pass gate token request."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .model_lab_pass_gate_receipt import ModelLabPassGateReceipt


class ModelLabPassGateLaneRead(BaseModel):
    """One lane read, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    lane: str
    kind: str
    receipt: ModelLabPassGateReceipt | None
    passed: bool

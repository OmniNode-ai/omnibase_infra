# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Receipt model of the lab-pass gate token request."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .model_lab_pass_gate_check import ModelLabPassGateCheck


class ModelLabPassGateReceipt(BaseModel):
    """One receipt's verdict and its checks, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    result: str
    checks: tuple[ModelLabPassGateCheck, ...]

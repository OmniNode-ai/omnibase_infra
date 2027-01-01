# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Check model of the lab-pass gate token request."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelLabPassGateCheck(BaseModel):
    """One check's outcome, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    outcome: str

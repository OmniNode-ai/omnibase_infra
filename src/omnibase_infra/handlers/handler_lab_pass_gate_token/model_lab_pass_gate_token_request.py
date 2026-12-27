# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request model for the lab-pass gate token compute node."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelLabPassGateCheck(BaseModel):
    """One check's outcome, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    outcome: str


class ModelLabPassGateReceipt(BaseModel):
    """One receipt's verdict and its checks, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    result: str
    checks: tuple[ModelLabPassGateCheck, ...]


class ModelLabPassGateLaneRead(BaseModel):
    """One lane read, read off a dataclass by attribute."""

    model_config = ConfigDict(frozen=True, from_attributes=True, extra="ignore")

    lane: str
    kind: str
    receipt: ModelLabPassGateReceipt | None
    passed: bool


class ModelLabPassGateTokenRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    delivered_sha: str
    subject_sha: str
    lab_dev_lane: str
    any_of_lanes: tuple[str, ...]
    any_of: tuple[ModelLabPassGateLaneRead, ...]
    all_of: tuple[ModelLabPassGateLaneRead, ...]
    exact_selection: bool
    timed_out: bool

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verdict of the C16 receipt-identity check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict


class ModelC16ReceiptIdentityResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    outcome: str
    detail: str = ""
    probes: tuple[dict[str, object], ...] = ()
    error_message: str | None = None

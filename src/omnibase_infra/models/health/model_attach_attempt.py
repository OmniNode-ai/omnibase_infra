# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelAttachAttempt (OMN-28648)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)


class ModelAttachAttempt(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[ModelContractAttachResult, ...]

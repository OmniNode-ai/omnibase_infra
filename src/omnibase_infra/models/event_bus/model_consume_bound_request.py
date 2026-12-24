# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The contract whose consume bound is being resolved (OMN-25856)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ModelConsumeBoundRequest(BaseModel):
    """One contract, by the key of its store entry and its declaration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_key: str = Field(
        min_length=1, description="The contract's name, its store entry's key."
    )
    contract_path: Path = Field(description="The node's contract.yaml.")


__all__ = ["ModelConsumeBoundRequest"]

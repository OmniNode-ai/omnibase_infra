# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelUnwrapLossLevel (OMN-28674)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.enums.enum_unwrap_loss_verdict import EnumUnwrapLossVerdict


class ModelUnwrapLossLevel(BaseModel):
    """A record of the protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transport_keys: frozenset[str]
    domain_keys_lost: frozenset[str]
    unknown_keys: frozenset[str]
    verdict: EnumUnwrapLossVerdict


__all__ = ["ModelUnwrapLossLevel"]

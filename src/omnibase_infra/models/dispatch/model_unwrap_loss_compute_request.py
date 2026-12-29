# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""ModelUnwrapLossComputeRequest (OMN-28674)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelUnwrapLossComputeRequest(BaseModel):
    """The declared input of the node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outer_keys: frozenset[str]
    inner_keys: frozenset[str]
    envelope_field_names: frozenset[str]
    wrapper_keys: frozenset[str]
    marker_keys: frozenset[str]
    registered_wire_keys: frozenset[str] | None


__all__ = ["ModelUnwrapLossComputeRequest"]

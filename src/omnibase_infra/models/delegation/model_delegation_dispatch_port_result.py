# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dispatch port node's answer: the terminal's result.

OMN-18925. ``result`` is the flattened delegate-skill shape the dispatch
port returns to its caller.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelDelegationDispatchPortResult(BaseModel):
    """The terminal's result, as the dispatch port returns it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    result: dict[str, object]


__all__ = ["ModelDelegationDispatchPortResult"]

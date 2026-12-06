# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Typed input of the delegate human-output node."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class ModelDelegateHumanOutputRequest(BaseModel):
    """One serialized delegate receipt to say to a person."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    envelope: dict[str, object]
    state_root: Path
    plain: bool = True


__all__ = ["ModelDelegateHumanOutputRequest"]

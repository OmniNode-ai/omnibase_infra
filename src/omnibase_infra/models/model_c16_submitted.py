# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One C16 probe submission as the gateway answered it (OMN-18925)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelC16Submitted:
    """A submit's answer; ``refused`` holds the earlier sends the gateway refused."""

    submit_status: int | None
    workflow_id: str | None
    correlation_id: str
    error: str | None
    resent: bool = False
    refused: tuple[ModelC16Submitted, ...] = ()

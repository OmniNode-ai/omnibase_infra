# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Where the lab shadow roll hands a request to be run (OMN-27565)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from omnibase_infra.models.model_lab_shadow_roll_request import (
    ModelLabShadowRollRequest,
)


@runtime_checkable
class ProtocolLabShadowRollSink(Protocol):
    """A queue that takes one request and runs it later, off the caller's thread."""

    def submit(self, request: ModelLabShadowRollRequest) -> None:
        """Queue ``request``."""
        ...

    def shutdown(self) -> None:
        """Stop taking requests."""
        ...


__all__ = ["ProtocolLabShadowRollSink"]

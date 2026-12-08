# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for the deploy agent's job store (OMN-26369)."""

from __future__ import annotations

from typing import Protocol


class ProtocolQueuedJobStore(Protocol):
    """The job store call that records a superseded command."""

    def record_superseded(
        self,
        *,
        correlation_id: str,
        command: object,
        superseded_by_sha: str,
        superseded_by_correlation_id: str,
        reason: str,
    ) -> object: ...

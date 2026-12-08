# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for one superseded queued command (OMN-26369)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.protocols.protocol_queued_at_offset import ProtocolQueuedAtOffset


class ProtocolQueuedSupersession(Protocol):
    """A queued command replaced by a newer one, with the reason."""

    superseded: ProtocolQueuedAtOffset
    superseded_by_sha: str
    superseded_by_correlation_id: str
    reason: str

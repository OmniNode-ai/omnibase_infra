# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for a queued command read at a stream offset (OMN-26369)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.protocols.protocol_queued_command import ProtocolQueuedCommand


class ProtocolQueuedAtOffset(Protocol):
    """A queued command and the offset it was read at."""

    offset: int

    @property
    def command(self) -> ProtocolQueuedCommand: ...

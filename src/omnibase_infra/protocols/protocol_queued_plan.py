# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for a queued request priority plan (OMN-26369)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from omnibase_infra.protocols.protocol_queued_supersession import (
    ProtocolQueuedSupersession,
)


class ProtocolQueuedPlan(Protocol):
    """The part of a priority plan the agent reads: what it superseded."""

    superseded: Sequence[ProtocolQueuedSupersession]

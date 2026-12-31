# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's consumer, as far as recording a dropped command reads it (OMN-26485)."""

from __future__ import annotations

from typing import Protocol

from omnibase_infra.protocols.protocol_instance_router import ProtocolInstanceRouter
from omnibase_infra.protocols.protocol_job_store import ProtocolJobStore


class ProtocolDroppingConsumer(Protocol):
    """``router`` is ``None`` when the agent loaded no routing table."""

    router: ProtocolInstanceRouter | None
    job_store: ProtocolJobStore

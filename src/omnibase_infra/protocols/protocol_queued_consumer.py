# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Structural protocol for the deploy agent's queued command consumer (OMN-26369)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from omnibase_infra.protocols.protocol_queued_job_store import ProtocolQueuedJobStore
from omnibase_infra.protocols.protocol_queued_supersession import (
    ProtocolQueuedSupersession,
)


class ProtocolQueuedConsumer(Protocol):
    """The consumer surface the supersession callback uses."""

    job_store: ProtocolQueuedJobStore
    on_superseded: Callable[[ProtocolQueuedSupersession], object] | None

    def _command_payload(self, message: object) -> object: ...

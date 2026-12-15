# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
from __future__ import annotations

from typing import Protocol
from uuid import UUID

from omnibase_infra.protocols.protocol_recorded_job import ProtocolRecordedJob


class ProtocolJobLoader(Protocol):
    """The job store's one read the refusal check uses."""

    def load(self, correlation_id: UUID) -> ProtocolRecordedJob | None: ...

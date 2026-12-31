# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What a caller of the consumer attach verdict depends on (OMN-28648)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
        ModelConsumerAttachVerdictComputeRequest,
    )
    from omnibase_infra.models.health.model_consumer_attach_verdict_compute_result import (
        ModelConsumerAttachVerdictComputeResult,
    )


@runtime_checkable
class ProtocolConsumerAttachVerdict(Protocol):
    """Grades one set of consumer attach readings."""

    def handle(
        self,
        request: ModelConsumerAttachVerdictComputeRequest,
    ) -> ModelConsumerAttachVerdictComputeResult:
        """The grade, the dimensions, the counts and the gate status of the readings."""
        ...


__all__ = ["ProtocolConsumerAttachVerdict"]

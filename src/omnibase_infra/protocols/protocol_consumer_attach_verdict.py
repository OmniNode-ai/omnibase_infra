# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What a caller of the consumer attach verdict depends on (OMN-28648)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from omnibase_infra.models.health.model_attach_grading_verdict import (
        ModelAttachGradingVerdict,
    )
    from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
        ModelConsumerAttachVerdictComputeRequest,
    )


@runtime_checkable
class ProtocolConsumerAttachVerdict(Protocol):
    """Grades one set of consumer attach readings."""

    async def grade(
        self,
        request: ModelConsumerAttachVerdictComputeRequest,
    ) -> ModelAttachGradingVerdict:
        """The grade, the dimensions and the gate status of the readings."""
        ...


__all__ = ["ProtocolConsumerAttachVerdict"]

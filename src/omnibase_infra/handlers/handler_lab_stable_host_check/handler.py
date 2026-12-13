# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""HandlerLabStableHostCheck: do the lab hosts run the pinned runtime digest and answer?

Pure: the host work reads each host's digest and health, this decides.

Ticket: OMN-27245
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.lab_stable.model_lab_stable_host_check_request import (
    ModelLabStableHostCheckRequest,
)
from omnibase_infra.models.lab_stable.model_lab_stable_host_check_result import (
    ModelLabStableHostCheckResult,
)
from omnibase_infra.models.lab_stable.model_lab_stable_host_reading import (
    ModelLabStableHostReading,
)
from omnibase_infra.models.lab_stable.model_lab_stable_host_verdict import (
    ModelLabStableHostVerdict,
)

_HEALTHY = 200


class HandlerLabStableHostCheck:
    """Judge each host's reading against the pinned digest of one image."""

    @property
    def handler_type(self) -> EnumHandlerType:
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelLabStableHostCheckRequest
    ) -> ModelLabStableHostCheckResult:
        """Return one verdict per reading and the overall result."""
        pinned = {image.name: image.current.digest for image in request.pin.images}
        if request.pinned_image not in pinned:
            raise ValueError(f"pin names no image {request.pinned_image}")
        expected = pinned[request.pinned_image]
        verdicts = tuple(_judge(r, expected) for r in request.readings)
        answering = sum(1 for v in verdicts if v.state == "ok")
        ok = all(v.state == "ok" for v in verdicts) and (
            answering >= request.min_answering_hosts
        )
        return ModelLabStableHostCheckResult(verdicts=verdicts, ok=ok)


def _judge(
    reading: ModelLabStableHostReading, expected: str
) -> ModelLabStableHostVerdict:
    if reading.digest != expected:
        return ModelLabStableHostVerdict(
            host=reading.host,
            state="drift",
            reason=f"running digest {reading.digest} differs from pin {expected}",
        )
    if reading.health_status != _HEALTHY:
        return ModelLabStableHostVerdict(
            host=reading.host,
            state="unhealthy",
            reason=f"health status {reading.health_status} at {reading.runtime_address}",
        )
    return ModelLabStableHostVerdict(
        host=reading.host, state="ok", reason="on the pin and answering"
    )

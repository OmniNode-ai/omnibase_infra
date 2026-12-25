# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The attach reading the health page serves (OMN-18975).

The boot pass produces one aggregate. Contracts that did not attach are retried,
and deferred contracts attach on their first request, so the page folds every
later attempt into the boot reading: the newest result per contract wins.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

from omnibase_core.types import JsonType
from omnibase_infra.event_bus.enum_runtime_readiness_state import (
    EnumRuntimeReadinessState,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.event_bus.model_runtime_attach_readiness import (
    ModelRuntimeAttachReadiness,
)
from omnibase_infra.runtime.models.model_component_health import ModelComponentHealth

type AttachAttemptCallback = Callable[[Sequence[ModelContractAttachResult]], None]


class AttachReading:
    """The boot aggregate and the newest later attempt per contract."""

    def __init__(self) -> None:
        self.boot: ModelRuntimeAttachReadiness | None = None
        self._later: dict[str, ModelContractAttachResult] = {}

    def record(self, results: Sequence[ModelContractAttachResult]) -> None:
        """Fold in attempts made after boot."""
        for result in results:
            self._later[result.contract_name] = result

    def recording(self, then: AttachAttemptCallback) -> AttachAttemptCallback:
        """An attach-attempt callback that updates this reading and calls *then*."""

        def on_attempt(results: Sequence[ModelContractAttachResult]) -> None:
            self.record(results)
            then(results)

        return on_attempt

    def current(self) -> ModelRuntimeAttachReadiness | None:
        """The boot reading with every later attempt folded in."""
        if self.boot is None or not self._later:
            return self.boot
        merged = {r.contract_name: r for r in self.boot.results}
        merged.update(self._later)
        return ModelRuntimeAttachReadiness.from_results(tuple(merged.values()))


def runtime_wiring_component(
    readiness: ModelRuntimeAttachReadiness,
    registered: object,
    last_healthy_timestamps: dict[str, str],
    now: str,
) -> ModelComponentHealth:
    """The ``runtime_wiring`` entry of the health components map (OMN-15512).

    A DEGRADED aggregate is a degraded component and FAILED an unhealthy one.
    It does not change the endpoint's HTTP status: a runtime stays live with
    unattached contracts by design (OMN-13237).
    """
    not_ready = sorted(r.contract_name for r in readiness.not_ready_results)
    details: dict[str, JsonType] = {
        "state": readiness.state.value,
        "required_contracts": readiness.required_contracts,
        "attached_contracts": readiness.attached_contracts,
        "not_ready_contract_count": len(not_ready),
        "registered_handler_count": len(registered)
        if isinstance(registered, list | tuple)
        else 0,
        "not_ready_contracts": cast("list[JsonType]", not_ready),
    }
    if readiness.state is EnumRuntimeReadinessState.READY:
        last_healthy_timestamps["runtime_wiring"] = now
        return ModelComponentHealth.healthy(
            name="runtime_wiring", last_healthy=now, details=details
        )
    factory = (
        ModelComponentHealth.degraded
        if readiness.state is EnumRuntimeReadinessState.DEGRADED
        else ModelComponentHealth.unhealthy
    )
    return factory(
        name="runtime_wiring",
        error=(
            f"{len(not_ready)} contract(s) did not attach "
            f"(state={readiness.state.value}): {', '.join(not_ready)}; query the "
            f"runtime_manifests projection for the per-topic detail"
        ),
        last_healthy=last_healthy_timestamps.get("runtime_wiring"),
        details=details,
    )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Readiness-gate status naming the contracts that block ``/ready`` (OMN-17372).

This is the payload the ``contract_attach`` supplemental readiness probe puts
on ``/ready``'s ``supplemental_readiness`` block, so a 503 says WHICH contracts
are not attached rather than only that the runtime is not ready.

Related Tickets:
    - OMN-17372: readiness must require the wired command topics.
    - OMN-13237: the per-contract boot interleave that produces the results.
    - OMN-14758: the supplemental readiness probe seam this rides.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.runtime.enums.enum_contract_attach_gate_phase import (
    EnumContractAttachGatePhase,
)


class ModelContractAttachGateStatus(BaseModel):
    """Which required contracts are attached, and which block readiness.

    Attributes:
        phase: Lifecycle phase of the gate.
        ready: Whether every required contract reported ATTACHED.
        required_contracts: Contract names the gate requires, sorted.
        attached_contracts: Required contracts that reported ATTACHED, sorted.
        not_ready_contracts: Required contracts that reported NOT_READY, sorted.
        failed_contracts: Required contracts that reported FAILED, sorted.
        pending_contracts: Required contracts with no result yet, sorted.
        excluded_contracts: Contracts that subscribe a command topic but that the
            boot interleave reported it will NEVER attempt (OMN-17372), dropped
            from ``required_contracts`` unless they have a NOT_READY or FAILED
            result of their own.
        failure: Why the status could not be judged; absent when it was.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: EnumContractAttachGatePhase
    ready: bool
    required_contracts: tuple[str, ...] = Field(default_factory=tuple)
    attached_contracts: tuple[str, ...] = Field(default_factory=tuple)
    not_ready_contracts: tuple[str, ...] = Field(default_factory=tuple)
    failed_contracts: tuple[str, ...] = Field(default_factory=tuple)
    pending_contracts: tuple[str, ...] = Field(default_factory=tuple)
    excluded_contracts: tuple[ModelContractAttachExclusion, ...] = Field(
        default_factory=tuple
    )
    failure: str | None = None

    def summary_line(self) -> str:
        """One line naming how many contracts attached and which are not.

        Emitted on every transition and on every ``/ready`` scrape of a blocked
        lane, so the blocking contract names are readable without parsing JSON.
        """
        parts = [
            f"{len(self.attached_contracts)}/{len(self.required_contracts)} contracts attached",
            *(
                f"{label}=[{', '.join(names)}]"
                for label, names in (
                    ("failed", self.failed_contracts),
                    ("not_ready", self.not_ready_contracts),
                    ("pending", self.pending_contracts),
                )
                if names
            ),
            self.failure,
        ]
        return ", ".join(filter(None, parts))


__all__: list[str] = ["ModelContractAttachGateStatus"]

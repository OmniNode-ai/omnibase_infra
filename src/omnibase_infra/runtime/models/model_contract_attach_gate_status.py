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
        """Render one line naming how many contracts attached and which are not.

        OMN-18550: this account already existed in the fields above and reached
        only the ``/ready`` HTTP body. The container log format renders a
        record's message and not its structured ``extra``, so a reader watching
        a boot saw ``Readiness check failed: runtime is not ready`` and nothing
        else -- no way to tell a slow boot from a wedged one. The sentence is
        built here, beside the fields it reads, so the generic readiness seam in
        ``RuntimeHostProcess`` can place it without learning this model's shape.

        Outstanding contracts are listed under their own disposition because
        they mean different things: FAILED was tried and refused, NOT_READY was
        tried and has not converged, pending was never attempted.
        """
        attached = len(self.attached_contracts)
        required = len(self.required_contracts)
        parts = [f"{attached}/{required} contracts attached"]
        for label, names in (
            ("failed", self.failed_contracts),
            ("not_ready", self.not_ready_contracts),
            ("pending", self.pending_contracts),
        ):
            if names:
                parts.append(f"{label}=[{', '.join(names)}]")
        return ", ".join([*parts, *filter(None, [self.failure])])


__all__: list[str] = ["ModelContractAttachGateStatus"]

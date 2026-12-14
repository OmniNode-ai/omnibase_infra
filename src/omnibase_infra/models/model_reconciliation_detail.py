# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Per-contract detail carried by the reconciliation-exhausted warning.

Moved out of ``handler_wiring`` (OMN-27237) so that module does not grow.
"""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)


class ModelReconciliationDetail(BaseModel):
    """Why each still-unattached contract never attached.

    OMN-15578: readiness failures carry per-contract reason and detail.
    OMN-18110: the attach STATUS and detail ride alongside them, because a
    FAILED attach has an empty ``readiness.failures`` (readiness passed).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    readiness_failures: dict[str, list[dict[str, str]]] = Field(default_factory=dict)
    attach_failures: dict[str, dict[str, str]] = Field(default_factory=dict)

    @classmethod
    def from_pending(
        cls, pending: Mapping[str, ModelContractAttachResult]
    ) -> ModelReconciliationDetail:
        return cls(
            readiness_failures={
                name: [
                    {"topic": f.topic, "reason": f.reason.value, "detail": f.detail}
                    for f in (result.readiness.failures if result.readiness else ())
                ]
                for name, result in pending.items()
            },
            attach_failures={
                name: {"status": result.status.value, "detail": result.detail}
                for name, result in pending.items()
            },
        )

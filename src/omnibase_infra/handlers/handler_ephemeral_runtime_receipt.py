# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 OmniNode Team
"""HandlerEphemeralRuntimeReceipt — reads a run report into one receipt (OMN-27241).

Pure: the verdict is PASS only when the runtime started, the positive control
listed it while up, teardown ran clean and every residue read was empty. A
failed step is a FAIL whatever the cause; the receipt always names the
candidate digest the runtime was asked to run.
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.lab_proof.enum_lab_proof_step_id import EnumLabProofStepId
from omnibase_infra.models.ephemeral_runtime.enum_ephemeral_runtime_verdict import (
    EnumEphemeralRuntimeVerdict,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_receipt import (
    ModelEphemeralRuntimeReceipt,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_receipt_request import (
    ModelEphemeralRuntimeReceiptRequest,
)

_ID = EnumLabProofStepId
_RESIDUE = (_ID.RESIDUE_CONTAINERS, _ID.RESIDUE_VOLUMES, _ID.RESIDUE_NETWORKS)


class HandlerEphemeralRuntimeReceipt:
    """Folds a run report into the receipt of one ephemeral runtime."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """Architectural role: infrastructure handler."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Behavioral classification: compute (pure)."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelEphemeralRuntimeReceiptRequest
    ) -> ModelEphemeralRuntimeReceipt:
        """Return the receipt; a step that never ran counts as not ok."""
        report = request.report

        def ok(step_id: EnumLabProofStepId) -> bool:
            observed = report.get(step_id)
            return observed is not None and observed.ok

        started = ok(_ID.UP)
        proven_up = ok(_ID.HEALTH_RUNTIME_MAIN)
        torn_down = ok(_ID.DOWN)
        residue_empty = all(ok(step_id) for step_id in _RESIDUE)
        passed = started and proven_up and torn_down and residue_empty
        return ModelEphemeralRuntimeReceipt(
            proof_slug=request.request.proof_slug,
            compose_project="onex-" + request.plan.run_key,
            candidate_digest=request.request.candidate_digest,
            host=request.plan.host,
            proved_sha=request.plan.subject.proved_sha,
            started=started,
            proven_up=proven_up,
            torn_down=torn_down,
            residue_empty=residue_empty,
            verdict=(
                EnumEphemeralRuntimeVerdict.PASS
                if passed
                else EnumEphemeralRuntimeVerdict.FAIL
            ),
            started_at=report.started_at,
            finished_at=report.finished_at,
        )


__all__ = ["HandlerEphemeralRuntimeReceipt"]

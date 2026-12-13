# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A run report read against the plan that produced it (OMN-27241)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.lab_proof.model_lab_proof_plan import ModelLabProofPlan
from omnibase_infra.lab_proof.model_lab_proof_run_report import (
    ModelLabProofRunReport,
)
from omnibase_infra.models.ephemeral_runtime.model_ephemeral_runtime_request import (
    ModelEphemeralRuntimeRequest,
)


class ModelEphemeralRuntimeReceiptRequest(BaseModel):
    """The request, the plan rendered from it and what the run effect observed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request: ModelEphemeralRuntimeRequest
    plan: ModelLabProofPlan
    report: ModelLabProofRunReport


__all__ = ["ModelEphemeralRuntimeReceiptRequest"]

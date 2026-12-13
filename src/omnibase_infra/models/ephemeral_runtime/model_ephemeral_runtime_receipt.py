# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The receipt of one ephemeral runtime proof, naming its digest (OMN-27241)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.ephemeral_runtime.enum_ephemeral_runtime_verdict import (
    EnumEphemeralRuntimeVerdict,
)


class ModelEphemeralRuntimeReceipt(BaseModel):
    """What one runtime did: the digest it ran, whether it came up and whether it is gone."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proof_slug: str
    compose_project: str
    candidate_digest: str
    host: str
    proved_sha: str
    started: bool
    proven_up: bool
    torn_down: bool
    residue_empty: bool
    verdict: EnumEphemeralRuntimeVerdict
    started_at: str
    finished_at: str


__all__ = ["ModelEphemeralRuntimeReceipt"]

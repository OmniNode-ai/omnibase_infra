# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The request for one ephemeral runtime: one proof, one candidate digest (OMN-27241)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from omnibase_infra.lab_proof.model_lab_proof_subject import ModelLabProofSubject


class ModelEphemeralRuntimeRequest(BaseModel):
    """What to start: the proof's identity, the digest it runs and where it runs.

    The runtime's names and ports derive from ``proof_slug`` alone, so the same
    proof always maps to the same project and two proofs never share one.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    proof_slug: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    host: str = Field(min_length=1)
    candidate_digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    subject: ModelLabProofSubject
    infra_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    workdir_root: str = Field(min_length=1)
    compose_file: str = Field(min_length=1)
    port_min: int = Field(ge=1024, le=65535)
    port_max: int = Field(ge=1024, le=65535)
    up_timeout_seconds: int = Field(ge=1)
    step_timeout_seconds: int = Field(ge=1)

    @model_validator(mode="after")
    def _port_range_holds_three_ports(self) -> ModelEphemeralRuntimeRequest:
        if self.port_max - self.port_min < 2:
            raise ValueError("port_max must leave room for three ports above port_min")
        return self


__all__ = ["ModelEphemeralRuntimeRequest"]

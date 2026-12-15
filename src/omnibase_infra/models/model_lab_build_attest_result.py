# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab build attest: the verdict with its evidence (OMN-27641)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ModelLabBuildAttestResult(BaseModel):
    """Whether the push and attestation happened, and what was read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool = Field(description="Pushed (or already identical) and attested.")
    noop: bool = Field(
        default=False, description="Every image was already in the registry unchanged."
    )
    evidence: str = Field(min_length=1, description="What was read or done.")
    attestation_path: Path | None = Field(
        default=None, description="The attestation file, when one exists."
    )

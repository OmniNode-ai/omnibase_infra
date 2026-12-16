# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab build attest: what the build step hands over after the images exist (OMN-27641)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ModelLabBuildAttestRequest(BaseModel):
    """One merge build: its images, its provenance and where to push and attest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tag: str = Field(min_length=1, description="The merge tag, <stamp>-<sha8>.")
    images: dict[str, str] = Field(
        min_length=1, description="Image name to the local image ref the build made."
    )
    provenance: dict[str, object] = Field(
        description="The image's build-provenance.json, as read from the build."
    )
    push_registry: str = Field(min_length=1, description="The lab registry address.")
    repository_prefix: str = Field(
        min_length=1,
        description="The registry namespace pushed to; one identity may push there.",
    )
    attestation_dir: Path = Field(description="Where the attestation file is written.")
    lane_health_ok: bool = Field(
        default=True,
        description="The Docker lane health result. Carried for the "
        "record only: the push and the attestation never read it.",
    )
    command_timeout_seconds: int = Field(default=60, ge=1)
    push_timeout_seconds: int = Field(default=900, ge=1)

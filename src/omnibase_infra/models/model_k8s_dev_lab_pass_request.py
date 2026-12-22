# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to publish the lab Kubernetes dev lane's lab-pass receipt (OMN-18145)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelK8sDevLabPassRequest(BaseModel):
    """Where the proven build is recorded and how its receipt is published."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proven_build_path: str = Field(min_length=1)
    registry_url: str = Field(min_length=1)
    registry_repository: str = Field(min_length=1)
    namespace: str = Field(min_length=1)
    repo: str = "OmniNode-ai/omnibase_infra"
    workflow: str = "k8s-dev-lab-pass-receipt.yml"
    ref: str = "dev"
    writer_lane: str = Field(min_length=1)
    onex_command: str = "onex"
    timeout_seconds: float = Field(default=120.0, gt=0)

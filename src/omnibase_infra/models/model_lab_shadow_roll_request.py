# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Lab shadow roll: what is asked of one roll (OMN-27565)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class ModelLabShadowRollRequest(BaseModel):
    """One merge's shadow roll: frozen inputs, nothing read from the next job."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha: str = Field(description="The merged omnibase_infra sha the Docker roll built.")
    correlation_id: str | None = Field(
        default=None, description="The deploy command this roll follows."
    )
    capture_sha: str = Field(description="The sha the captured images belong to.")
    runtime_image: str = Field(
        description="The runtime image tagged under the dev lane lock."
    )
    infra_migrate_image: str = Field(
        description="The infra migrate image built under the dev lane lock."
    )
    capture_error: str | None = Field(
        default=None, description="Why the capture failed, when it did."
    )
    kubeconfig: Path | None = Field(
        default=None,
        description="The lab-deploy kubeconfig; None means no deploy identity.",
    )
    namespace: str = Field(
        description="The one namespace the roll applies into; empty means not configured."
    )
    apply_script: str = Field(
        description="The apply script's path inside the archived overlay source; "
        "empty means not configured."
    )
    api_repository: str = Field(
        description="The registry repository of the onex-api image carried forward; "
        "empty means not configured."
    )
    cloud_migrate_repository: str = Field(
        description="The registry repository of the cloud-migrate image carried "
        "forward; empty means not configured."
    )
    push_registry: str = Field(
        min_length=1, description="host:port the Docker daemon pushes to."
    )
    pull_registry: str = Field(
        min_length=1, description="host:port the cluster's nodes pull from."
    )
    budget_seconds: int = Field(gt=0, description="Bound on the apply.")
    command_timeout_seconds: int = Field(
        gt=0, description="Bound on each short command (tag, read, get)."
    )
    push_timeout_seconds: int = Field(gt=0, description="Bound on each image push.")
    work_dir: Path = Field(description="Scratch directory for the archive and apply.")

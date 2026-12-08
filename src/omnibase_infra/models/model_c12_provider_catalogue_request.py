# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C12 provider-catalogue check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC12ProviderCatalogueRequest(BaseModel):
    """Arguments of ``scripts/ci/c12_provider_catalogue_probe.py``.

    A ``replay_path`` grades recorded observer output; without one the probe
    reads the deployed ``container`` through docker.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c12_provider_catalogue_probe.py"
    replay_path: str = ""
    container: str = "omninode-runtime"
    docker_bin: str = "docker"
    observe_timeout_seconds: float = Field(
        description="Seconds one probe request may take; the schedule sets it."
    )
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )

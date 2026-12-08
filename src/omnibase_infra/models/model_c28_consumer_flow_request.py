# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C28 consumer-flow check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelC28ConsumerFlowRequest(BaseModel):
    """Arguments of ``scripts/ci/c28_consumer_flow_probe.py``.

    A ``replay_path`` grades a recorded observation; without one the probe reads
    the lane named by ``compose_project`` at ``base_url``. Both come from the
    deployment's store settings, never from this repository.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c28_consumer_flow_probe.py"
    replay_path: str = ""
    compose_project: str = ""
    base_url: str = ""
    docker_bin: str = "docker"
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )

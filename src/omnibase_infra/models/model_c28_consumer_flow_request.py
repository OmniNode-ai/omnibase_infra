# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to run the C28 consumer-flow check (OMN-26963)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess


class ModelC28ConsumerFlowRequest(BaseModel):
    """Arguments of the C28 check: the probe script's, or the bus access's.

    A ``replay_path`` grades a recorded observation; without one the probe reads
    the lane named by ``compose_project`` at ``base_url``. Both come from the
    deployment's store settings, never from this repository.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_script: str = "scripts/ci/c28_consumer_flow_probe.py"
    # OMN-28024: how the check reaches the lane. The consumer runs in a runtime
    # with no container runtime socket, so it reads the lane over HTTP, the bus and
    # the analytics database ("bus") in its own process; "docker" runs the probe
    # script, which reads the lane through the lane's containers.
    lane_access: Literal["docker", "bus"] = "bus"
    bus_access: ModelC28BusAccess = Field(default_factory=ModelC28BusAccess)
    replay_path: str = ""
    compose_project: str = ""
    base_url: str = ""
    docker_bin: str = "docker"
    record_path: str = ""
    timeout_seconds: float = Field(
        description="Seconds the probe process may run; the schedule sets it."
    )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runtime policy contract model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from omnibase_infra.models.contracts.model_dev_broker_memory_policy import (
    ModelDevBrokerMemoryPolicy,
)
from omnibase_infra.models.model_dev_recreate_policy import ModelDevRecreatePolicy
from omnibase_infra.models.model_topic_partitions import ModelTopicPartitions
from omnibase_infra.runtime.models.model_runtime_profile_policy import (
    ModelRuntimeProfilePolicy,
)

# OMN-17150: ``lakshman`` is a fifth, COLLABORATOR-class lane. It is dev-class
# (fully mutable, owned by one external collaborator), never stability-class:
# it is deliberately absent from ``preflight_lane_deploy_attribution``'s
# GOVERNED_LANES and GRANT_INTERLOCK_LANES, and from omni_home's
# no-raw-prod-bypass matcher. No promotion grant may resolve against it.
# tests/ci/test_lakshman_lane_governance_boundary.py pins that, both ways.
RuntimeProfileName = Literal[
    "dev", "stability-test", "judge", "prod", "lakshman", "dogfood"
]


class ModelRuntimePolicyContract(BaseModel):
    """Contract-owned runtime policy rendered into deployment env."""

    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)

    name: Literal["runtime_policy"]
    version: int = Field(ge=1)
    active_runtime_packages: tuple[str, ...] = Field(min_length=1)
    llm_cloud_endpoint_host_allowlist: tuple[str, ...] = Field(default=())
    bifrost_vertex_gemini_endpoint_url: str = Field(min_length=1)
    google_cloud_project: str = Field(min_length=1)
    google_cloud_location: str = Field(min_length=1)
    omnimemory_memgraph_port: int = Field(ge=1, le=65535)
    # OMN-14297: arch-graph query/populate EFFECT nodes read a single flat
    # ${env.ARCH_GRAPH_BOLT_URI} (no per-lane prefix — see contract.yaml of
    # node_architecture_graph_{populate,query}_effect), so this is rendered
    # as one top-level var, matching omnimemory_memgraph_port's pattern
    # rather than the per-profile omnimemory_memgraph_host pattern.
    arch_graph_bolt_uri: str = Field(min_length=1)
    # OMN-20275: dev broker only, OPERATOR-CONSENT 2026-10-27T06:37:48Z;
    # bounds are ModelDevBrokerMemoryPolicy's, checked below.
    dev_redpanda_memory: str = Field(min_length=1, max_length=32)
    dev_redpanda_mem_limit: str = Field(min_length=1, max_length=32)
    auxiliary_services_omnimemory_enabled: bool
    # OMN-25912: the dev runtime recreate window the deploy agent reads from the rendered env.
    dev_recreate_window: ModelDevRecreatePolicy
    # OMN-26724: the partitions a new topic gets and the most any topic may have.
    topic_partitions: ModelTopicPartitions
    profiles: dict[RuntimeProfileName, ModelRuntimeProfilePolicy]

    @field_validator("active_runtime_packages")
    @classmethod
    def _packages_are_unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("active runtime packages must be unique")
        return value

    @field_validator("llm_cloud_endpoint_host_allowlist")
    @classmethod
    def _cloud_hosts_are_exact_hostnames(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        normalized: list[str] = []
        for hostname in value:
            host = hostname.strip().lower().rstrip(".")
            if not host or "://" in host or "/" in host or ":" in host:
                msg = (
                    "llm_cloud_endpoint_host_allowlist entries must be bare "
                    f"hostnames, got {hostname!r}"
                )
                raise ValueError(msg)
            normalized.append(host)
        if len(set(normalized)) != len(normalized):
            raise ValueError("llm cloud endpoint host allowlist entries must be unique")
        return tuple(normalized)

    @model_validator(mode="after")
    def _dev_broker_within_consent(self) -> ModelRuntimePolicyContract:
        ModelDevBrokerMemoryPolicy(
            dev_redpanda_memory=self.dev_redpanda_memory,
            dev_redpanda_mem_limit=self.dev_redpanda_mem_limit,
        )
        return self

    @model_validator(mode="after")
    def _requires_runtime_profiles(self) -> ModelRuntimePolicyContract:
        required = {"dev", "stability-test", "judge", "prod", "lakshman", "dogfood"}
        if (observed := set(self.profiles)) != required:
            msg = f"runtime policy profiles must be {sorted(required)}, got {sorted(observed)}"
            raise ValueError(msg)

        addresses: set[str] = set()
        for profile in self.profiles.values():
            for process in profile.processes.values():
                if (address := process.runtime_address) in addresses:
                    raise ValueError(f"duplicate runtime address {address}")
                addresses.add(address)
        return self

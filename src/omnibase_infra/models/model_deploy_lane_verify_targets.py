# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One deploy-agent instance's ``verify:`` block (OMN-19507, OMN-28127)."""

from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, ConfigDict, model_validator

from omnibase_infra.models.model_deploy_lane_verify_kubernetes import (
    ModelDeployLaneVerifyKubernetes,
)

#: The cluster DNS suffix a Kubernetes Service address carries.
_CLUSTER_DNS_SUFFIX: Final = "svc.cluster.local"

#: The fields only a Docker lane has: the deploy agent's HTTP surface (the agent
#: is a Docker-host process), the compose project and the four containers the
#: guards inspect. A Kubernetes lane declares none of them.
_DOCKER_ONLY_FIELDS: Final = (
    "deploy_agent_url",
    "compose_project",
    "runtime_container",
    "effects_container",
    "postgres_container",
    "broker_container",
)

_SERVICE_URL_RE: Final = re.compile(
    r"^http://(?P<service>[a-z0-9-]+)\.(?P<namespace>[a-z0-9-]+)\."
    + re.escape(_CLUSTER_DNS_SUFFIX)
    + r":(?P<port>\d+)(?:/[^\s]*)?$"
)


class ModelDeployLaneVerifyTargets(BaseModel):
    """What the per-merge verify job reads for the instance a merge was routed to.

    Two shapes, one of which a block must be. A Docker lane declares the deploy
    agent's URL, the compose project and the four containers. A Kubernetes lane
    declares ``kubernetes:`` and none of those, and each of its three readiness
    URLs must be the cluster address of a Service that block names (same
    namespace, same port), so a URL cannot drift from the Service it claims to
    read (OMN-28127).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    receipt_lane: str
    runner_labels: tuple[str, ...]
    deploy_agent_url: str | None = None
    main_url: str
    effects_url: str
    projection_url: str
    compose_project: str | None = None
    runtime_container: str | None = None
    effects_container: str | None = None
    postgres_container: str | None = None
    broker_container: str | None = None
    kubernetes: ModelDeployLaneVerifyKubernetes | None = None

    @model_validator(mode="after")
    def _one_shape(self) -> ModelDeployLaneVerifyTargets:
        declared = {name: getattr(self, name) for name in _DOCKER_ONLY_FIELDS}
        if self.kubernetes is None:
            missing = [name for name, value in declared.items() if value is None]
            if missing:
                raise ValueError(
                    f"a Docker lane declares {', '.join(missing)} (or declares "
                    "kubernetes: instead)"
                )
            return self
        present = [name for name, value in declared.items() if value is not None]
        if present:
            raise ValueError(
                f"a Kubernetes lane declares none of {', '.join(present)}: "
                "those name Docker objects"
            )
        services = (self.kubernetes.main, self.kubernetes.projection)
        for field, url in (
            ("main_url", self.main_url),
            ("effects_url", self.effects_url),
            ("projection_url", self.projection_url),
        ):
            match = _SERVICE_URL_RE.match(url)
            if match is None:
                raise ValueError(
                    f"{field}={url!r} is not a cluster Service address "
                    f"(http://<service>.<namespace>.{_CLUSTER_DNS_SUFFIX}:<port>)"
                )
            if match["namespace"] != self.kubernetes.namespace or not any(
                match["service"] == svc.service and int(match["port"]) == svc.port
                for svc in services
            ):
                raise ValueError(
                    f"{field}={url!r} is the address of no Service the "
                    f"kubernetes: block declares in namespace "
                    f"{self.kubernetes.namespace!r}"
                )
        return self

    def lane_env(self) -> dict[str, str]:
        """The verify job's lane environment, written once to ``$GITHUB_ENV``.

        A Docker lane writes its deploy agent, compose project and containers; a
        Kubernetes lane writes its namespace and none of those, so a step that
        reads a container name from the environment finds it unset and stops
        rather than inspecting a Docker object that is not there (OMN-28127).
        """
        env = {
            "RECEIPT_LANE": self.receipt_lane,
            "DEV_LANE_MAIN_URL": self.main_url,
            "DEV_LANE_EFFECTS_URL": self.effects_url,
            "DEV_LANE_PROJECTION_URL": self.projection_url,
        }
        if self.kubernetes is not None:
            env["DEV_LANE_KUBERNETES_NAMESPACE"] = self.kubernetes.namespace
            return env
        docker = {
            "DEPLOY_AGENT_URL": self.deploy_agent_url,
            "DEV_LANE_COMPOSE_PROJECT": self.compose_project,
            "DEV_LANE_RUNTIME_CONTAINER": self.runtime_container,
            "DEV_LANE_EFFECTS_CONTAINER": self.effects_container,
            "DEV_LANE_POSTGRES_CONTAINER": self.postgres_container,
            "DEV_LANE_BROKER_CONTAINER": self.broker_container,
        }
        env.update({key: value for key, value in docker.items() if value is not None})
        return env

    def docker_target(
        self, lane: str, container: str | None, compose_project: str | None
    ) -> tuple[str, str]:
        """The (runtime container, compose project) a container-label guard reads.

        A Kubernetes lane has neither, and no default stands in for one: the guard
        refuses it by name instead of reading another lane's container. An explicit
        value that contradicts the lane refuses rather than silently winning: a guard
        reading one lane and receipting another is the OMN-18420 shape.
        """
        if self.runtime_container is None or self.compose_project is None:
            namespace = self.kubernetes.namespace if self.kubernetes else "none"
            raise ValueError(
                f"lane {lane!r} is verified against Kubernetes Services "
                f"(namespace {namespace}): it has no container whose revision label "
                "this guard reads, and no default container stands in for one "
                "(OMN-28127)"
            )
        for given, declared, flag in (
            (container, self.runtime_container, "--container"),
            (compose_project, self.compose_project, "--compose-project"),
        ):
            if given is not None and given != declared:
                raise ValueError(
                    f"{flag}={given!r} contradicts lane {lane!r}, whose declared "
                    f"value is {declared!r}"
                )
        return self.runtime_container, self.compose_project

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The Kubernetes Services a deploy lane is verified against (OMN-28127)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_deploy_lane_verify_kubernetes_endpoint import (
    ModelDeployLaneVerifyKubernetesEndpoint,
)


class ModelDeployLaneVerifyKubernetes(BaseModel):
    """The ``kubernetes:`` block of a ``verify:`` block in ``config/deploy_lane_routing.yaml``.

    ``main`` serves the runtime's main and (when the effects role is folded into main,
    OMN-23333) effects surfaces; ``projection`` serves the projection API.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    namespace: str
    main: ModelDeployLaneVerifyKubernetesEndpoint
    projection: ModelDeployLaneVerifyKubernetesEndpoint

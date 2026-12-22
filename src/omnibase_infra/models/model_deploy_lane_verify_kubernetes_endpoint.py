# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One Kubernetes address a deploy lane's verify URL is the address of (OMN-28127)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelDeployLaneVerifyKubernetesEndpoint(BaseModel):
    """A Service name and the port its verify URL reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    service: str
    port: int

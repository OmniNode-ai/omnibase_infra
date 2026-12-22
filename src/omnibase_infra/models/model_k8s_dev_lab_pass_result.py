# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Outcome of publishing the lab Kubernetes dev lane's receipt (OMN-18145)."""

from pydantic import BaseModel, ConfigDict


class ModelK8sDevLabPassResult(BaseModel):
    """``dispatched`` for one sha, or ``refused`` with the reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    outcome: str
    sha: str = ""
    tag: str = ""
    error_message: str | None = None

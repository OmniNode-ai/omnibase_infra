# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The agent and checkout one deploy-agent self-check runs against (OMN-26494)."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict


class ModelDevAgentSelfCheckRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The candidate's ``DeployAgent``, built in the self-check's own process.
    agent: object
    #: The candidate checkout, whose recreate window policy the gate reads.
    repo_root: Path

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""How a local git probe runs: a timeout and the environment it runs in (OMN-27896)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

__all__ = ["ModelGitRun"]


class ModelGitRun(BaseModel):
    """The timeout and the git-location-free environment of one probe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timeout: float
    env: dict[str, str]

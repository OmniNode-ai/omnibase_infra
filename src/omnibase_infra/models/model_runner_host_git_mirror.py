# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The git mirror one runner host serves to its pools (OMN-28212)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerHostGitMirror(BaseModel):
    """Where a host's mirror units live and how its runners reach the mirror.

    One mirror serves every pool of the host. ``units`` are repo-relative paths
    of the service files that install it. ``client_host`` is the value the
    host's compose files set as ``OMNI_GIT_MIRROR_HOST``; empty means the
    job-started hook's own default address reaches the daemon.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    units: tuple[str, ...] = Field(..., min_length=1)
    client_host: str = ""


__all__ = ["ModelRunnerHostGitMirror"]

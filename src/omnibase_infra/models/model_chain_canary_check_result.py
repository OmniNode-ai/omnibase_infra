# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Verdict of the end-to-end chain canary check (OMN-26963)."""

from pydantic import BaseModel, ConfigDict


class ModelChainCanaryCheckResult(BaseModel):
    """Verdict pass, fail or could_not_run; only a green chain is success."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    success: bool
    outcome: str
    verdict: str = ""
    detail: str = ""
    links_proven: int = 0
    links_total: int = 0
    error_message: str | None = None

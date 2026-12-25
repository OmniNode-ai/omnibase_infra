# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which throwaway runners have finished and which are still awaited (OMN-28147)."""

from pydantic import BaseModel, ConfigDict


class ModelRunnerEphemeralCompletionResult(BaseModel):
    """Every requested runner is in exactly one of the two tuples."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    finished: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()

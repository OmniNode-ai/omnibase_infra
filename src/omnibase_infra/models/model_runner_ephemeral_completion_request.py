# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Request to tell which throwaway runners have finished their job (OMN-28147)."""

from pydantic import BaseModel, ConfigDict, Field


class ModelRunnerEphemeralCompletionRequest(BaseModel):
    """The awaited runners and what was read of their containers.

    Each line is ``<name> <status> <exit code> <finished-line count>``. A runner
    with no line of that shape was not read and stays pending.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    runner_names: tuple[str, ...] = Field(min_length=1)
    container_lines: tuple[str, ...] = ()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which throwaway runners have finished and which are still awaited (OMN-28147)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelRunnerEphemeralCompletionResult(BaseModel):
    """error: the host was unread, so every requested runner stays pending."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: Literal["ok", "error"]
    finished: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    error_message: str | None = None

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the deploy agent decided about building one dev merge sha (OMN-26431)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelDevMergeBuildDecisionRequest(BaseModel):
    """One decision of the deploy agent about one dev merge sha, as the row states it.

    ``runtime_class`` is the AC1 vocabulary of the rebuild trigger: ``NON_RUNTIME`` for a
    sha whose changed paths are all declared not-runtime (no build follows), ``PUBLISHED``
    for a sha the trigger published a rebuild command for, ``DETECTED_NOT_PUBLISHED`` for a
    sha the agent found ahead of the lane on its own (its idle converge) with no command.

    ``result`` is the agent's answer for a runtime sha: ``queued`` (``job`` names the job),
    ``deferred`` (``reason`` names the gate, ``earliest_start`` the earliest start when it
    is computable) or ``refused`` (``reason`` names the verdict). A ``NON_RUNTIME`` sha has
    no result.

    ``queued_behind`` (OMN-26369) is the answer for a command the agent has received and left
    waiting: ``position`` is the number of commands that run before it (the one the agent just
    accepted included) and ``earliest_start`` the time those take at the recent mean service time.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    repository: str = Field(min_length=1)
    trigger_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    runtime_class: Literal["NON_RUNTIME", "PUBLISHED", "DETECTED_NOT_PUBLISHED"]
    result: Literal["queued", "queued_behind", "deferred", "refused", ""] = ""
    reason: str = ""
    job: str = ""
    #: The recorded verdict class of the failed job a ``failed_head`` refusal names (OMN-26493).
    verdict_class: str = ""
    correlation: str = ""
    #: A ``queued_behind`` command's place in the queue: commands that run before it.
    position: int | None = Field(default=None, ge=1)
    earliest_start: datetime | None = None
    #: OMN-26703: seconds from the oldest merge the running build lacks to ``decided_at``, and the
    #: declared age past which a dev build reads NOT_WORKING; ``None`` when the age was not read.
    oldest_unbuilt_merge_age_s: int | None = Field(default=None, ge=0)
    max_merge_age_s: int | None = Field(default=None, ge=1)
    decided_at: datetime

    @property
    def late(self) -> bool:
        """Whether the oldest unbuilt merge has waited past the declared age."""
        return (
            self.oldest_unbuilt_merge_age_s is not None
            and self.max_merge_age_s is not None
            and self.oldest_unbuilt_merge_age_s > self.max_merge_age_s
        )

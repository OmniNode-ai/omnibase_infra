# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One command queued behind a build that is about to start, and what that build carries (OMN-26369)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from omnibase_infra.models.model_queued_request_entry import ModelQueuedRequestEntry


class ModelQueuedTailFoldRequest(BaseModel):
    """Whether the build ``runner`` starts at ``now`` already carries ``candidate``.

    ``same_work`` is the priority node's static answer for the pair (lane, scope, services, build
    source, no pinned image or rollback, no redelivered copy). ``contained_in_runner`` is the agent's
    git answer: the candidate's sha is at or behind the runner's ref, ``None`` for a comparison the
    host could not make.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    runner: ModelQueuedRequestEntry
    candidate: ModelQueuedRequestEntry
    same_work: bool
    contained_in_runner: bool | None
    now: datetime

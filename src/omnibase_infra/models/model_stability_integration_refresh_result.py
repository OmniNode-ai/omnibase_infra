# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""What the stability integration refresh did (OMN-26715)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelStabilityIntegrationRefreshResult(BaseModel):
    """Outcome, the heads built, the image and the rollback target.

    ``rollback_target`` holds one ``(service, image_id)`` pair per service, read
    before the first change. ``seconds_to_healthy`` is -1 when /health never
    read 200 inside the window. A ``planned`` outcome (``plan_only``) carries the
    heads, ``merged_changes`` (one ``(repository, merge commit subject)`` per
    change the integration branch holds over dev), the declared
    ``excluded_pull_requests``, the rollback target and the ``build_plan`` lines;
    nothing was changed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: Literal["refreshed", "rolled_back", "build_failed", "refused", "planned"]
    heads: tuple[tuple[str, str], ...] = ()
    deploy_tags: tuple[tuple[str, str], ...] = ()
    built_image_digest: str = ""
    rollback_target: tuple[tuple[str, str], ...] = ()
    seconds_to_healthy: float = -1.0
    detail: str = ""
    merged_changes: tuple[tuple[str, str], ...] = ()
    excluded_pull_requests: tuple[tuple[str, str], ...] = ()
    build_plan: tuple[str, ...] = ()

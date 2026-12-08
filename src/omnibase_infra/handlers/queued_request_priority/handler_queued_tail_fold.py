# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Which queued commands the build that starts already carries (OMN-26369).

THE RECORD
----------
omnibase_infra#6582 merged to dev and reached the dev lane 91 minutes later with no build-decision
row: its command sat in the deploy agent's queue behind commands for other repositories, each
costing a full build. A workspace build resolves every sibling at JOB START (``stage_workspace.sh``
follows each sibling's newest dev tag; only a command's ``sibling_tags`` pin one), so the build the
agent starts now carries what any followed repository merged before now, and the infra tree at the
runner's ref. A queued command that build carries needs no build of its own.

THE RULE
--------
A candidate is carried when it is the same work as the runner (the priority handler's static
rules, passed in as a fact), its sha is at or behind the runner's ref, and its source repository's merge is staged:
an infra merge by that ancestry alone, a sibling merge when the runner builds the whole workspace
and the command was requested before the build starts. A command not made by the CI trigger is a
deliberate request and is never folded. Pure: ``handle(request) -> decision``, no clock, no I/O.
"""

from __future__ import annotations

import re
from typing import Final

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.models.model_queued_request_entry import ModelQueuedRequestEntry
from omnibase_infra.models.model_queued_tail_fold_decision import (
    ModelQueuedTailFoldDecision,
)
from omnibase_infra.models.model_queued_tail_fold_request import (
    ModelQueuedTailFoldRequest,
)

#: ``requested_by`` of a command the CI rebuild trigger published: ``gha/<repository>/...``.
_CI_REQUESTER: Final = re.compile(r"^gha/([a-z][a-z0-9_]*)/")

#: The scopes whose build rebuilds every workspace image, and so re-stages every sibling.
_WORKSPACE_SCOPES: Final = frozenset({"full", "runtime"})

_INFRA: Final = "omnibase_infra"


def _no(reason: str) -> ModelQueuedTailFoldDecision:
    return ModelQueuedTailFoldDecision(carried=False, reason=reason)


class HandlerQueuedTailFold:
    """Decide whether the starting build carries a queued command (contract-bound, pure)."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the pure compute role."""
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the deterministic compute category."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(
        self, request: ModelQueuedTailFoldRequest
    ) -> ModelQueuedTailFoldDecision:
        runner, candidate = request.runner, request.candidate
        if not request.same_work:
            return _no("not the same work as the build")
        if request.contained_in_runner is not True:
            return _no("its sha is not shown to be at or behind the build's ref")
        match = _CI_REQUESTER.match(candidate.requested_by)
        if match is None:
            return _no("a deliberate request is never folded")
        source = match.group(1)
        if source == _INFRA:
            return ModelQueuedTailFoldDecision(
                carried=True, reason="an infra merge whose ref is in the build"
            )
        if not self._workspace_sourced(runner):
            return _no(f"the build does not stage the whole workspace, so not {source}")
        if candidate.requested_at is None or request.now <= candidate.requested_at:
            return _no(f"it was not requested before the build starts, so not {source}")
        return ModelQueuedTailFoldDecision(
            carried=True,
            reason=f"the workspace build stages {source} at job start, after this "
            f"command was requested at {candidate.requested_at.isoformat()}",
        )

    @staticmethod
    def _workspace_sourced(entry: ModelQueuedRequestEntry) -> bool:
        return (
            entry.scope in _WORKSPACE_SCOPES
            and not entry.services
            and not entry.pinned_image
            and entry.build_source == "workspace"
        )

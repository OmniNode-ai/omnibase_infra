# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev build join rule: never deploy a dominated vector, rebuild at the join (OMN-27318 AC1).

Every dispatch carries a per-repository monotonic merge sequence. A vector at or below what
the lane runs in every repository is dominated and refused. A vector at or above it
everywhere and above it somewhere deploys as is. A vector ahead in one repository and behind
in another is never deployed as is: the dispatch rebuilds at the join, the newest sequence
of each repository, so no merge is permanently missed. A repository absent from a vector
counts as sequence 0. Pure: no clock, no I/O.
"""

from __future__ import annotations

from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.enums.enum_dev_build_join_verdict import EnumDevBuildJoinVerdict
from omnibase_infra.models.model_dev_build_join_decision import (
    ModelDevBuildJoinDecision,
)
from omnibase_infra.models.model_dev_build_join_request import (
    ModelDevBuildJoinRequest,
)
from omnibase_infra.models.model_merge_sequence import ModelMergeSequence


def _table(vector: tuple[ModelMergeSequence, ...]) -> dict[str, int]:
    table: dict[str, int] = {}
    for entry in vector:
        table[entry.repo] = max(table.get(entry.repo, 0), entry.sequence)
    return table


def _vector(table: dict[str, int]) -> tuple[ModelMergeSequence, ...]:
    return tuple(
        ModelMergeSequence(repo=repo, sequence=table[repo]) for repo in sorted(table)
    )


class HandlerDevBuildJoin:
    """Decide how an incoming build vector meets the vector the dev lane runs."""

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the pure compute role."""
        return EnumHandlerType.COMPUTE_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the deterministic compute category."""
        return EnumHandlerTypeCategory.COMPUTE

    def handle(self, request: ModelDevBuildJoinRequest) -> ModelDevBuildJoinDecision:
        running = _table(request.running)
        incoming = _table(request.incoming)
        repos = sorted(running.keys() | incoming.keys())
        ahead = any(incoming.get(r, 0) > running.get(r, 0) for r in repos)
        behind = any(incoming.get(r, 0) < running.get(r, 0) for r in repos)
        if not ahead:
            return ModelDevBuildJoinDecision(
                verdict=EnumDevBuildJoinVerdict.REFUSE_DOMINATED,
                target=_vector(running),
            )
        if not behind:
            return ModelDevBuildJoinDecision(
                verdict=EnumDevBuildJoinVerdict.DEPLOY, target=_vector(incoming)
            )
        return ModelDevBuildJoinDecision(
            verdict=EnumDevBuildJoinVerdict.REBUILD_AT_JOIN,
            target=_vector(
                {r: max(running.get(r, 0), incoming.get(r, 0)) for r in repos}
            ),
        )

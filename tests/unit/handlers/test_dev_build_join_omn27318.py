# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev build join rule (OMN-27318 AC1).

Builds at A2 B1 and A1 B2 end with a build at A2 B2, and a dominated sequence vector is
refused: the deploy never ends on either input build and never deploys the dominated one.
"""

from __future__ import annotations

import pytest

from omnibase_infra.enums.enum_dev_build_join_verdict import EnumDevBuildJoinVerdict
from omnibase_infra.handlers.dev_build_join.handler_dev_build_join import (
    HandlerDevBuildJoin,
)
from omnibase_infra.models.model_dev_build_join_decision import (
    ModelDevBuildJoinDecision,
)
from omnibase_infra.models.model_dev_build_join_request import (
    ModelDevBuildJoinRequest,
)
from omnibase_infra.models.model_merge_sequence import ModelMergeSequence

pytestmark = pytest.mark.unit


def _vec(**seq: int) -> tuple[ModelMergeSequence, ...]:
    return tuple(ModelMergeSequence(repo=r, sequence=n) for r, n in sorted(seq.items()))


def _as_dict(vec: tuple[ModelMergeSequence, ...]) -> dict[str, int]:
    return {m.repo: m.sequence for m in vec}


def _run(
    running: dict[str, int], incoming: dict[str, int]
) -> ModelDevBuildJoinDecision:
    return HandlerDevBuildJoin().handle(
        ModelDevBuildJoinRequest(running=_vec(**running), incoming=_vec(**incoming))
    )


def test_concurrent_vectors_rebuild_at_the_join() -> None:
    decision = _run({"A": 2, "B": 1}, {"A": 1, "B": 2})
    assert decision.verdict is EnumDevBuildJoinVerdict.REBUILD_AT_JOIN
    assert _as_dict(decision.target) == {"A": 2, "B": 2}
    # the end state is neither input build
    assert _as_dict(decision.target) not in ({"A": 2, "B": 1}, {"A": 1, "B": 2})


def test_join_is_symmetric() -> None:
    first = _run({"A": 1, "B": 2}, {"A": 2, "B": 1})
    assert _as_dict(first.target) == {"A": 2, "B": 2}


def test_dominated_vector_is_refused() -> None:
    decision = _run({"A": 2, "B": 2}, {"A": 1, "B": 2})
    assert decision.verdict is EnumDevBuildJoinVerdict.REFUSE_DOMINATED
    assert _as_dict(decision.target) == {"A": 2, "B": 2}


def test_equal_vector_is_refused_as_dominated() -> None:
    assert (
        _run({"A": 2, "B": 2}, {"A": 2, "B": 2}).verdict
        is EnumDevBuildJoinVerdict.REFUSE_DOMINATED
    )


def test_strictly_ahead_vector_deploys_as_is() -> None:
    decision = _run({"A": 1, "B": 1}, {"A": 2, "B": 1})
    assert decision.verdict is EnumDevBuildJoinVerdict.DEPLOY
    assert _as_dict(decision.target) == {"A": 2, "B": 1}


def test_repository_absent_from_running_counts_as_zero() -> None:
    decision = _run({"A": 2}, {"B": 1})
    assert decision.verdict is EnumDevBuildJoinVerdict.REBUILD_AT_JOIN
    assert _as_dict(decision.target) == {"A": 2, "B": 1}


def test_negative_sequence_is_rejected() -> None:
    with pytest.raises(ValueError):
        ModelMergeSequence(repo="A", sequence=-1)

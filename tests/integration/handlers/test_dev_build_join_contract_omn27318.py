# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve the dev build join handler from its node contract and run it (OMN-27318)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

from omnibase_infra.enums.enum_dev_build_join_verdict import EnumDevBuildJoinVerdict
from omnibase_infra.models.model_dev_build_join_request import (
    ModelDevBuildJoinRequest,
)
from omnibase_infra.models.model_merge_sequence import ModelMergeSequence

pytestmark = pytest.mark.integration

_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_dev_build_join_compute/contract.yaml"
)


def _vec(**seq: int) -> tuple[ModelMergeSequence, ...]:
    return tuple(ModelMergeSequence(repo=r, sequence=n) for r, n in sorted(seq.items()))


def test_contract_routed_handler_joins_concurrent_vectors() -> None:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    route = contract["handler_routing"]["handlers"][0]
    assert route["operation"] == "dev_build_join.decide"
    module = importlib.import_module(route["handler"]["module"])
    handler = getattr(module, route["handler"]["name"])()

    decision = handler.handle(
        ModelDevBuildJoinRequest(running=_vec(A=2, B=1), incoming=_vec(A=1, B=2))
    )

    assert decision.verdict is EnumDevBuildJoinVerdict.REBUILD_AT_JOIN
    assert {m.repo: m.sequence for m in decision.target} == {"A": 2, "B": 2}

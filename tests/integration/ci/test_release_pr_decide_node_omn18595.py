# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The release-PR decide node resolves and runs through its own contract (OMN-18595).

The contract declares the handler by module and class; the test resolves that
handler the way the runtime does and checks a newer candidate supersedes the
lower-version release PR, and that an unreadable candidate refuses and closes
nothing.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.handlers.handler_release_pr_decide import (
    EnumReleasePrAction,
    ModelReleaseBranchPr,
    ModelReleasePrDecideRequest,
)

pytestmark = pytest.mark.integration

_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_release_pr_decide_compute/contract.yaml"
)


def _handler() -> Any:
    contract = yaml.safe_load(_CONTRACT.read_text(encoding="utf-8"))
    declared = contract["handler_routing"]["handlers"][0]["handler"]
    module = importlib.import_module(declared["module"])
    return getattr(module, declared["name"])()


def _request(candidate_sha: str) -> ModelReleasePrDecideRequest:
    return ModelReleasePrDecideRequest(
        candidate_sha=candidate_sha,
        open_prs=(),
        remote_branch_sha="",
        version="0.4.350",
        release_prs=(
            ModelReleaseBranchPr(
                number=7242, branch="automation/release-0.4.333-omn-18595"
            ),
            ModelReleaseBranchPr(
                number=7730, branch="automation/release-0.4.350-omn-18595"
            ),
        ),
    )


def test_contract_declared_handler_supersedes_lower_release_pr() -> None:
    plan = _handler().handle(_request("c" * 40))
    assert plan.action == EnumReleasePrAction.OPEN
    assert [p.number for p in plan.supersede] == [7242]


def test_contract_declared_handler_refuses_and_closes_nothing() -> None:
    plan = _handler().handle(_request("not-a-sha"))
    assert plan.action == EnumReleasePrAction.REFUSE
    assert plan.supersede == ()

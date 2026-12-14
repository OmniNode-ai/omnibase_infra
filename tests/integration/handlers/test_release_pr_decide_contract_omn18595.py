# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The release PR decide handler, loaded from its node contract (OMN-18595)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "src/omnibase_infra/nodes/node_release_pr_decide_compute"


def test_contract_declared_handler_plans_the_lower_version_supersede() -> None:
    spec = yaml.safe_load((NODE / "contract.yaml").read_text())["handler_routing"][
        "handlers"
    ][0]["handler"]
    module = importlib.import_module(spec["module"])
    handler = getattr(module, spec["name"])()

    request = module.ModelReleasePrDecideRequest(
        candidate_sha="c" * 40,
        open_prs=(),
        remote_branch_sha="",
        version="0.4.350",
        release_prs=(
            module.ModelReleaseBranchPr(
                number=7242, branch="automation/release-0.4.333-omn-18595"
            ),
            module.ModelReleaseBranchPr(
                number=7730, branch="automation/release-0.4.350-omn-18595"
            ),
        ),
    )
    plan = handler.handle(request).to_dict()

    assert plan["supersede"] == [
        {"number": 7242, "branch": "automation/release-0.4.333-omn-18595"}
    ]

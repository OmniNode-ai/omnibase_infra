# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27039: the committed placement map declares the private chain canary pool.

The Lab Probe Windows check refuses a workflow placed by ``vars.NAME`` unless the
committed map holds a value for that repository, so the value lands before the
workflows that read it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

POLICY = Path(__file__).resolve().parents[2] / "config" / "runner_routing_policy.yaml"


def test_the_private_infra_entry_declares_the_lab_probe_pool() -> None:
    placements = yaml.safe_load(POLICY.read_text(encoding="utf-8"))[
        "probe_placement_variables"
    ]
    others = {
        repo: values
        for repo, values in placements.items()
        if repo not in {"omnibase_infra", "omnimarket"}
    }
    assert len(others) == 1
    (values,) = others.values()
    assert values["LAB_PROBE_RUNS_ON_JSON"] == '["self-hosted","omnibase-verify"]'

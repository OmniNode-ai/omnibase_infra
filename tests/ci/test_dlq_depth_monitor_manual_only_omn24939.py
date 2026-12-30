# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dead-letter depth workflow runs by hand only (OMN-24939).

The periodic measurement is the dlq-depth condition of the lab alarm node, run by the lab. A schedule added back here
would measure the same topics a second time from a public job.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = (
    Path(__file__).resolve().parents[2]
    / ".github"
    / "workflows"
    / "dlq-depth-monitor.yml"
)


def test_dlq_depth_cronjob_replaces_schedule_workflow_runs_by_hand_only() -> None:
    document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as the boolean True.
    triggers = document.get("on", document.get(True))
    assert set(triggers) == {"workflow_dispatch"}

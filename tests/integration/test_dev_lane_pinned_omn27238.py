# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The tracked dev agent unit pins the dev lane, and a recorded failure does not move it (OMN-27238).

The fence is read from the tracked ``deploy-agent-dev.service`` through the agent's own
lane policy, so a change to the unit that unpins the dev lane fails here. The failed job
is a real recorded dev job record: on a pinned fence the post-failure converge reads it
and still starts no dev build.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from deploy_agent.lane_policy import (
    ENV_ALLOWED_LANES,
    ENV_INTEGRATION_LANE,
    load_allowed_lanes_from_env,
)

from omnibase_infra.nodes.node_deploy_job_reading_effect.runtime_post_failure_converge import (
    PostFailureConverge,
    dev_lane_is_pinned,
    latest_terminal_dev_job,
)

pytestmark = pytest.mark.integration

_ROOT = Path(__file__).resolve().parents[2]
_UNIT = _ROOT / "scripts" / "deploy-agent" / "deploy" / "deploy-agent-dev.service"
_FIXTURE = _ROOT / "tests" / "fixtures" / "dev_job_a7474c42" / "job_record.json"


def _unit_environment() -> dict[str, str]:
    pairs = re.findall(r"^Environment=(\w+)=(\S*)$", _UNIT.read_text(), re.MULTILINE)
    return dict(pairs)


def _unit_fence(monkeypatch: pytest.MonkeyPatch) -> frozenset[str]:
    environment = _unit_environment()
    for name in (ENV_ALLOWED_LANES, ENV_INTEGRATION_LANE):
        monkeypatch.setenv(name, environment.get(name, ""))
    return frozenset(load_allowed_lanes_from_env())


def test_the_tracked_dev_agent_unit_pins_the_dev_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert dev_lane_is_pinned(_unit_fence(monkeypatch))


def test_a_recorded_failed_dev_job_starts_no_dev_build_on_the_unit_fence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shutil.copy(_FIXTURE, tmp_path / "job.json")
    assert latest_terminal_dev_job(tmp_path) is not None
    accepted: list[object] = []
    host = SimpleNamespace(
        _router=object(),
        _allowed_lanes=_unit_fence(monkeypatch),
        job_store=SimpleNamespace(
            state_dir=tmp_path, accept=lambda *args: accepted.append(args)
        ),
    )

    def no_command() -> object:
        raise AssertionError("a pinned dev lane builds no converge command")

    assert PostFailureConverge(host, no_command).check() is None
    assert accepted == []

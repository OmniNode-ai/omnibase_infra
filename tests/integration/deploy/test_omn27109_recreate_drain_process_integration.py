# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27109 AC2: the stored drain bound reaches the real ``docker`` command line.

No runner is patched: the deploy agent's own subprocess calls run a ``docker``
executable put first on ``PATH``, which answers the drain read and records what
it was asked to do. The stop grace comes from the repository's compose files.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane

REPO_ROOT = Path(__file__).resolve().parents[3]
_IMAGE = "sha256:" + "a" * 64
_FAKE_DOCKER = f"""#!{sys.executable}
import json, sys
argv = sys.argv[1:]
with open({{log!r}}, "a") as handle:
    handle.write(json.dumps(argv) + "\\n")
if argv[0] == "exec":
    print("drain_seconds=240.0")
elif argv[0] == "inspect":
    print("{_IMAGE}" if "{{{{.Image}}}}" in argv else "running unhealthy 25")
"""


@pytest.fixture
def docker_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    log = tmp_path / "docker.jsonl"
    binary = tmp_path / "bin" / "docker"
    binary.parent.mkdir()
    binary.write_text(_FAKE_DOCKER.replace("{log!r}", repr(str(log))))
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    return log


def _calls(log: Path, verb: str) -> list[list[str]]:
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    return [argv for argv in calls if verb in argv]


def test_dev_redeploy_drains_inflight_on_a_real_wedged_restart(
    docker_log: Path,
) -> None:
    config = executor_mod.lane_config_for(EnumRuntimeLane.DEV).model_copy(
        update={
            "compose_files": (str(REPO_ROOT / "docker" / "docker-compose.infra.yml"),)
        }
    )
    guard = executor_mod.load_dev_boot_guard("handler_dev_boot_guard")

    with patch.object(executor_mod, "lane_config_for", lambda lane: config):
        assert guard.restart_if_wedged("c1", 100, execution=executor_mod) is True

    assert _calls(docker_log, "restart") == [["restart", "--time", "330", "c1"]]


def test_dev_redeploy_drains_inflight_on_a_real_member_recreate(
    docker_log: Path,
) -> None:
    member = executor_mod.load_dev_boot_guard(
        "nodes.node_dev_member_redeploy_effect.runtime_dev_member_redeploy"
    )

    member.redeploy_member(
        Mock(runtime_lane=EnumRuntimeLane.DEV, member="delegation:h1"),
        members={},
        delegation_members={"h1": {"hostname": "0-h1", "store_keys": {}}},
        agent_host="h1",
        agent_env={"KAFKA_BOOTSTRAP_SERVERS": "broker.example:19092"},
        build_image=lambda: _IMAGE,
        store_env=lambda row: {},
        compose_file=REPO_ROOT / "docker" / "docker-compose.dev-projection-member.yml",
        delegation_compose_file=REPO_ROOT
        / "docker"
        / "docker-compose.dev-delegation-member.yml",
    )

    ((up),) = _calls(docker_log, "up")
    assert up[up.index("--timeout") + 1] == "330"

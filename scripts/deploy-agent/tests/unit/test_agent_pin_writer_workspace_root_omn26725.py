# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The real deploy agent writes the product clone pin file on a dev job (OMN-26725).

THE RECORDED FAILURE
--------------------
``agent.py`` handed ``sys.modules[__name__]`` (itself) to ``runtime_overlay_revision.apply``, and
``WORKSPACE_ROOT`` lives only in ``deploy_agent/executor.py``. The writer found no such name, logged a
warning and wrote nothing, so ``pins.json`` never existed and every dev Done write was refused
``PRODUCT_CLONE_NOT_FRESH``.

This suite drives ``DeployAgent._execute_command`` (the real agent module, not a stand-in) for a dev
runtime job against a temporary registry root of eight tiny clones. The conftest stub of
``write_product_clone_pins`` is lifted by the ``product_clone_pin`` marker.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent import executor as executor_mod
from deploy_agent.agent import DeployAgent
from deploy_agent.job_state import JobStore

from .test_settle_releases_dev_lane_omn19501 import _cmd, _Executor

pytestmark = [
    pytest.mark.unit,
    pytest.mark.product_clone_pin,
    pytest.mark.real_settle_pool,
]

MODULE = "nodes.node_setup_local_provision_effect.runtime_overlay_revision"


def _git(clone: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        [
            "git",
            "-C",
            str(clone),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e.invalid",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[DeployAgent]:
    lock_dir = tmp_path / "lane-locks"
    lock_dir.mkdir()
    monkeypatch.setenv("ONEX_LANE_LOCK_DIR", str(lock_dir))
    monkeypatch.delenv("ONEX_LANE_LOCK_HELD", raising=False)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
    monkeypatch.setattr("deploy_agent.lock._LOCK_PATH", tmp_path / "deploy.lock")
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    monkeypatch.setattr(agent_mod, "publish_result", lambda payload, config: None)
    deploy_agent = DeployAgent(skip_self_update=True)
    deploy_agent.job_store = JobStore(tmp_path / "jobs")
    try:
        yield deploy_agent
    finally:
        deploy_agent._settle_pool.shutdown(wait=True)


def test_a_dev_job_writes_eight_pins_under_the_workspace_root(
    agent: DeployAgent, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = executor_mod.load_dev_boot_guard(MODULE)
    names = list(module.product_clone_pin_declaration(executor_mod)["repositories"])
    assert len(names) == 8
    registry = tmp_path / "registry"
    clones = {}
    for name in names:
        clones[name] = registry / name
        clones[name].mkdir(parents=True)
        _git(clones[name], "init", "-q")
        _git(clones[name], "commit", "-q", "--allow-empty", "-m", "first")
    monkeypatch.setattr(executor_mod, "WORKSPACE_ROOT", str(registry))
    monkeypatch.delenv("DEPLOY_AGENT_OVERLAY_HOME_CLONE", raising=False)
    events: list[str] = []
    monkeypatch.setattr(agent, "executor", _Executor(events))
    job = _cmd()
    agent.job_store.accept(job.correlation_id, job.model_dump(mode="json"))
    agent._execute_command(job)
    agent.drain_settle(timeout=30)
    path = registry / ".onex_state" / "product-clone-pin" / "pins.json"
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    assert len(loaded["pins"]) == 8
    assert {p["pinned_sha"] for p in loaded["pins"]} == {
        _git(c, "rev-parse", "HEAD") for c in clones.values()
    }

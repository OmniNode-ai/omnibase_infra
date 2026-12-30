# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""AC1 (OMN-26494): the deploy agent's self-check runs every idle tick and reports each raise."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent.agent import DeployAgent
from deploy_agent.idle_converge import IDLE_CONVERGE_REQUESTER
from deploy_agent.load_gate import EnumLoadGateVerdict

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SELF_CHECK_FILE = (
    REPO_ROOT
    / "src/omnibase_infra/nodes/node_dev_roll_events_effect"
    / "runtime_dev_agent_self_check.py"
)
RESTORE_REQUESTER = "agent/idle-restore"
POST_FAILURE_CONVERGE_REQUESTER = "agent/post-failure-converge"


def _self_check_module() -> ModuleType:
    """The self-check entry, loaded by path as the adoption gate runs it."""
    name = "omn26494_self_check_entry"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SELF_CHECK_FILE)
        assert spec is not None and spec.loader is not None
        module = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules[name]


def _agent_to_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DeployAgent:
    """The agent as the self-check's own entry builds it, on a dev-fenced host."""
    for name, value in (
        ("DEPLOY_AGENT_ALLOWED_LANES", "dev"),
        ("DEPLOY_AGENT_TRACKING_REF", "dev"),
        ("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092"),
        ("KAFKA_SECURITY_PROTOCOL", "PLAINTEXT"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ONEX_LEDGER_BUS_APPEND_COMMAND", raising=False)
    monkeypatch.setattr(agent_mod, "STATE_DIR", tmp_path / "agent-state")
    return DeployAgent(skip_self_update=True)


def test_agent_self_check_runs_every_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = _self_check_module()
    agent = _agent_to_check(tmp_path, monkeypatch)
    ran: list[str] = []

    def spying(real: Callable[..., object], tick: str) -> Callable[..., object]:
        def spy(*args: object) -> object:
            ran.append(tick)
            return real(*args)

        return spy

    for tick in ("_maybe_idle_restore", "_maybe_idle_converge"):
        monkeypatch.setattr(agent, tick, spying(getattr(agent, tick), tick))

    report = check.run_self_check(agent, REPO_ROOT)

    assert report.failures == {}
    assert report.exit_code == 0
    assert ran.count("_maybe_idle_restore") >= 1
    assert ran.count("_maybe_idle_converge") == 1
    # The real window gate saw each tick's own requester, on the dry-run announcement bus.
    assert set(report.announced) == {
        RESTORE_REQUESTER,
        IDLE_CONVERGE_REQUESTER,
        POST_FAILURE_CONVERGE_REQUESTER,
    }
    assert report.dispatched == 3


def _idle_branch_steps() -> set[str]:
    """Every method the poll loop offloads when the poll returned no command."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(DeployAgent.run)))
    branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "cmd is not None"
    )
    idle = branch.orelse[0]
    assert isinstance(idle, ast.If) and ast.unparse(idle.test) == "reason"
    return {
        ast.unparse(call.args[0]).removeprefix("self.")
        for statement in idle.orelse
        for call in ast.walk(statement)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "self._offload"
    }


def test_agent_self_check_runs_every_tick_of_the_idle_branch() -> None:
    """A step added to the poll loop's idle branch must be added to the self-check."""
    steps = _idle_branch_steps()
    checked = {attribute for _, attribute in _self_check_module().TICKS}

    # ``_job_reading`` logs every error itself (proved below), so it cannot stop the agent.
    assert "_job_reading" in steps
    assert steps - {"_job_reading"} == checked


def test_agent_self_check_runs_every_tick_that_can_raise_and_job_reading_cannot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent_to_check(tmp_path, monkeypatch)

    def boom(*args: object) -> None:
        raise RuntimeError("the job reading would not load")

    monkeypatch.setattr(agent_mod, "load_dev_boot_guard", boom)

    agent._job_reading("check_pin")


@pytest.mark.parametrize(
    ("attribute", "tick"),
    [
        ("_maybe_self_update_idle", "self_update_idle"),
        ("_maybe_reapply_branch_installs", "branch_installs"),
        ("_post_failure.check", "post_failure"),
        ("_maybe_converge_forward_migration", "forward_migration"),
    ],
)
def test_agent_self_check_runs_every_tick_and_reports_the_one_that_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attribute: str, tick: str
) -> None:
    check = _self_check_module()
    agent = _agent_to_check(tmp_path, monkeypatch)
    *owners, name = attribute.split(".")

    def boom(*args: object) -> None:
        raise RuntimeError(f"the {tick} tick raised")

    target = agent
    for owner in owners:
        target = getattr(target, owner)
    monkeypatch.setattr(target, name, boom)

    report = check.run_self_check(agent, REPO_ROOT)

    assert set(report.failures) == {tick}
    assert report.exit_code == 1


def test_agent_self_check_runs_every_tick_to_its_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each tick reaches the step that does its work, against a stand-in for that step."""
    check = _self_check_module()
    agent = _agent_to_check(tmp_path, monkeypatch)

    report = check.run_self_check(agent, REPO_ROOT)

    assert report.failures == {}
    assert report.effects == (
        "self_update:idle_heartbeat",
        "branch_installs:release-due",
        "branch_installs:check",
        "branch_installs:apply",
        "forward_migration:dev",
    )


def test_agent_self_check_runs_every_tick_on_a_loaded_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load gate that would defer must not stop a tick short of the recreate window."""
    check = _self_check_module()
    agent = _agent_to_check(tmp_path, monkeypatch)

    class _Deferring:
        verdict = EnumLoadGateVerdict.DEFER

        def check(self) -> _Deferring:
            return self

        def describe(self) -> str:
            return "defer: host loaded"

    monkeypatch.setattr(agent, "_load_gate", _Deferring(), raising=False)

    report = check.run_self_check(agent, REPO_ROOT)

    assert report.failures == {}
    assert report.dispatched == 3


def test_agent_self_check_runs_every_tick_and_exits_nonzero_when_one_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = _self_check_module()
    agent = _agent_to_check(tmp_path, monkeypatch)

    def boom(*args: object) -> None:
        raise RuntimeError("the idle converge tick raised")

    monkeypatch.setattr(agent, "_maybe_idle_converge", boom)

    report = check.run_self_check(agent, REPO_ROOT)

    assert set(report.failures) == {"idle_converge"}
    assert "the idle converge tick raised" in report.failures["idle_converge"]
    assert report.exit_code == 1
    # The restore before it and the ticks after it still ran: one raise does not hide
    # the others.
    assert RESTORE_REQUESTER in report.announced
    assert POST_FAILURE_CONVERGE_REQUESTER in report.announced
    assert "forward_migration:dev" in report.effects

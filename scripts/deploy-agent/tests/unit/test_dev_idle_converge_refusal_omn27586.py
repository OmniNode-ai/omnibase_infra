# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The dev idle converge survives a refusal and says why a head is unread (OMN-27586).

Recorded on the dev runtime host, 2026-12-14 (job 552bf285, and fd8123ad before it):

    idle converge: running 552bf285-... as agent/idle-converge-released: ... dev head 237d6956362e
    Cannot capture rollback for <integration lane>: no unique container for omninode-runtime in <its project>
    job failed: Refusing <integration lane> runtime deploy: no healthy, retained rollback point (lane reads healthy: )
    idle converge: already_attempted (omnimarket 237d6956362e was already converged on once)
    idle converge: head_unreadable (the omnimarket dev head could not be read)

The dev agent holds the integration lane (OMN-27238), so its converge is a build of that
lane and its rollback capture reads that lane's compose project. The project held two containers for
the ``omninode-runtime`` service: the serving one and a ``Created`` leftover of a recreate.
"""

from __future__ import annotations

import logging
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pytest
from deploy_agent import agent as agent_mod
from deploy_agent import executor as executor_mod
from deploy_agent.events import EnumRuntimeLane
from deploy_agent.executor import DeployExecutor, capture_rollback_point
from deploy_agent.idle_converge import (
    JOB_READING,
    EnumIdleConvergeVerdict,
    decide,
    read_dev_head,
    read_dev_head_with_cause,
    read_dev_tags_with_cause,
)
from deploy_agent.job_state import JobStore

from tests.unit.test_idle_converge_omn19509 import (
    HEAD,
    _agent,
    _inputs,
    _proc,
)

pytestmark = pytest.mark.unit

reading = executor_mod.load_dev_boot_guard(JOB_READING)
REFUSAL_PREFIX = reading.REFUSAL_PREFIX
_LANE = EnumRuntimeLane.STABILITY_TEST
_PROJECT = executor_mod.lane_config_for(_LANE).compose_project
_SERVING = "a1" * 32
_LEFTOVER = "b2" * 32
_RECORDED_REFUSAL = (
    f"Refusing {_LANE.value} runtime deploy: no healthy, retained rollback "
    "point (lane reads healthy: )"
)
_RECORDED_CAPTURE_WARNING = (
    f"Cannot capture rollback for {_LANE.value}: no unique container for "
    f"omninode-runtime in {_PROJECT}"
)


def _docker_ps(*, every: list[str], running: list[str]) -> Any:
    """``docker ps`` over the stability project: ``--all`` lists the leftover too."""

    def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        assert cmd[:2] == ["docker", "ps"]
        ids = every if "--all" in cmd else running
        return subprocess.CompletedProcess(cmd, 0, "\n".join(ids), "")

    return run


# --------------------------------------------------------------------------- #
# AC1: the rollback capture finds the serving container                         #
# --------------------------------------------------------------------------- #
def test_stability_rollback_waiver_capture_ignores_a_created_leftover() -> None:
    run = _docker_ps(every=[_LEFTOVER, _SERVING], running=[_SERVING])
    with patch("deploy_agent.executor._run", side_effect=run):
        found = DeployExecutor()._compose_service_container(
            EnumRuntimeLane.STABILITY_TEST, "omninode-runtime"
        )
    assert found == _SERVING


def test_stability_rollback_waiver_capture_two_serving_containers_stay_unresolved() -> (
    None
):
    run = _docker_ps(every=[_LEFTOVER, _SERVING], running=[_LEFTOVER, _SERVING])
    with patch("deploy_agent.executor._run", side_effect=run):
        found = DeployExecutor()._compose_service_container(
            EnumRuntimeLane.STABILITY_TEST, "omninode-runtime"
        )
    assert found == ""


def test_stability_rollback_waiver_capture_reads_the_recorded_project(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recorded job's lane: a leftover beside the serving container, both targets healthy."""
    executor = DeployExecutor()
    monkeypatch.setattr(
        executor,
        "_probe_runtime_health",
        lambda **_kw: (SimpleNamespace(status="pass", detail=""), None),
    )

    def run(cmd: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "ps"]:
            service = next(a for a in cmd if "compose.service=" in a).split("=")[-1]
            serving = service[:1] * 64
            if "--all" in cmd and service == "omninode-runtime":
                return subprocess.CompletedProcess(
                    cmd, 0, f"{_LEFTOVER}\n{serving}", ""
                )
            return subprocess.CompletedProcess(cmd, 0, serving, "")
        return subprocess.CompletedProcess(cmd, 0, "registry/omninode-runtime:dev", "")

    with (
        patch("deploy_agent.executor._run", side_effect=run),
        patch(
            "deploy_agent.executor._container_image_id",
            return_value="sha256:" + "c" * 64,
        ),
        patch("deploy_agent.executor._tag_image"),
        caplog.at_level(logging.WARNING, logger="deploy_agent.executor"),
    ):
        point = capture_rollback_point(executor, EnumRuntimeLane.STABILITY_TEST)

    assert _RECORDED_CAPTURE_WARNING not in caplog.text
    assert point is not None
    assert point.lane is EnumRuntimeLane.STABILITY_TEST


# --------------------------------------------------------------------------- #
# AC2: a converge whose job failed on a refusal is retried                      #
# --------------------------------------------------------------------------- #
def _jobs(tmp_path: Path) -> list[Any]:
    store = JobStore(tmp_path / "jobs")
    return [store.load(UUID(p.stem)) for p in (tmp_path / "jobs").glob("*.json")]


def _later(agent: Any) -> None:
    """The next minute-check, well past the idle wait the failed job started."""
    agent._idle_converge_last_check = None
    moment = datetime.now(UTC) + timedelta(hours=2)
    agent._idle_converge_now = lambda: moment


def _failing_rebuild(message: str) -> Any:
    def rebuild_scope(*_a: object, **_kw: object) -> list[str]:
        raise RuntimeError(message)

    return rebuild_scope


def test_idle_converge_already_attempted_is_lifted_when_the_job_failed_on_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=True)
    agent.executor.rebuild_scope = _failing_rebuild(_RECORDED_REFUSAL)

    agent._maybe_idle_converge()
    first = _jobs(tmp_path)
    assert [job.status for job in first] == ["failed"]
    assert first[0].errors == [_RECORDED_REFUSAL]

    _later(agent)
    agent._maybe_idle_converge()

    assert len(_jobs(tmp_path)) == 2, "the refused head is converged on again"
    assert (
        agent._idle_converge_last_verdicts["omnimarket"]
        is EnumIdleConvergeVerdict.CONVERGE
    )


def test_idle_converge_already_attempted_holds_after_a_failure_that_is_no_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control: a build that ran and failed is still staged once per head."""
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=True)
    agent.executor.rebuild_scope = _failing_rebuild("compose up timed out after 600s")

    agent._maybe_idle_converge()
    assert [job.status for job in _jobs(tmp_path)] == ["failed"]

    _later(agent)
    agent._maybe_idle_converge()

    assert len(_jobs(tmp_path)) == 1
    assert (
        agent._idle_converge_last_verdicts["omnimarket"]
        is EnumIdleConvergeVerdict.ALREADY_ATTEMPTED
    )


def test_idle_converge_already_attempted_refusal_prefix_is_the_waivers_own_text() -> (
    None
):
    waiver = executor_mod.load_dev_boot_guard("handler_stability_rollback_waiver")
    refusal = waiver.decide_waiver(
        lane=_LANE.value, scope="runtime", point_retained=False, readings=()
    )[4]
    assert refusal.startswith(REFUSAL_PREFIX)
    assert _RECORDED_REFUSAL.startswith(REFUSAL_PREFIX)


def test_idle_converge_already_attempted_still_stops_a_passed_head() -> None:
    decision = decide(_inputs(attempted_heads=frozenset({HEAD})))
    assert decision.verdict is EnumIdleConvergeVerdict.ALREADY_ATTEMPTED


# --------------------------------------------------------------------------- #
# AC3: head_unreadable names its cause                                          #
# --------------------------------------------------------------------------- #
def test_head_unreadable_detail_carries_the_cause() -> None:
    decision = decide(
        _inputs(head_ref=None, head_unread_cause="git ls-remote exited 128: no route")
    )
    assert decision.verdict is EnumIdleConvergeVerdict.HEAD_UNREADABLE
    assert decision.detail == (
        "the omnimarket dev head could not be read: git ls-remote exited 128: no route"
    )


def test_head_unreadable_without_a_cause_keeps_the_plain_detail() -> None:
    decision = decide(_inputs(head_ref=None))
    assert decision.detail == "the omnimarket dev head could not be read"


def test_head_unreadable_cause_of_a_failed_ls_remote(tmp_path: Path) -> None:
    def run(argv: list[str], timeout: int) -> Any:
        result = _proc("", 128)
        result.stderr = (
            "fatal: unable to access 'https://user:s3cret@github.invalid/o/r.git/': "
            "Could not resolve host\nsecond line"
        )
        return result

    head, cause = read_dev_head_with_cause(tmp_path, run=run)
    assert head is None
    assert "exited 128" in cause
    assert "Could not resolve host" in cause
    assert "s3cret" not in cause
    assert "second line" not in cause
    assert read_dev_head(tmp_path, run=run) is None


def test_head_unreadable_cause_of_a_timeout_and_a_missing_git(tmp_path: Path) -> None:
    def timed_out(argv: list[str], timeout: int) -> Any:
        raise subprocess.TimeoutExpired(argv, timeout)

    def missing(argv: list[str], timeout: int) -> Any:
        raise FileNotFoundError("git")

    assert "timed out" in read_dev_head_with_cause(tmp_path, run=timed_out)[1]
    assert "could not run git" in read_dev_head_with_cause(tmp_path, run=missing)[1]


def test_head_unreadable_cause_of_an_origin_with_no_dev_branch(tmp_path: Path) -> None:
    head, cause = read_dev_head_with_cause(tmp_path, run=lambda a, timeout: _proc(""))
    assert head is None
    assert "refs/heads/dev" in cause


def test_head_unreadable_cause_is_empty_when_the_head_reads(tmp_path: Path) -> None:
    def run(argv: list[str], timeout: int) -> Any:
        return _proc(f"{HEAD}\trefs/heads/dev\n")

    assert read_dev_head_with_cause(tmp_path, run=run) == (HEAD, "")


def test_head_unreadable_cause_of_unread_tags(tmp_path: Path) -> None:
    tags, cause = read_dev_tags_with_cause(
        tmp_path, tmp_path, run=lambda argv, timeout: _proc("", 2)
    )
    assert tags is None
    assert "exited 2" in cause


def test_head_unreadable_agent_reader_names_the_unset_registry_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OMNI_HOME", raising=False)
    monkeypatch.setattr(agent_mod, "_web_source", lambda: None)
    assert agent_mod._read_dev_head("omnimarket") is None
    assert "OMNI_HOME" in reading.head_unread_cause("omnimarket")


def test_head_unreadable_agent_reader_names_the_infra_clone_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(agent_mod, "REPO_DIR", str(tmp_path))
    monkeypatch.setattr(agent_mod, "_web_source", lambda: None)
    failed = subprocess.CompletedProcess([], 128, "", "fatal: not a git repository")
    with patch("deploy_agent.idle_converge.subprocess.run", return_value=failed):
        assert agent_mod._read_dev_head("omnibase_infra") is None
    assert "not a git repository" in reading.head_unread_cause("omnibase_infra")


def test_head_unreadable_agent_log_line_names_the_cause_for_both_dev_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    agent = _agent(tmp_path, monkeypatch, omnimarket_to_202=True)
    causes = {
        "omnimarket": "git ls-remote exited 128 in omnimarket: no route",
        "omnibase_infra": "git ls-remote timed out after 30s in omnibase_infra",
    }
    monkeypatch.setattr(reading, "head_unread_cause", causes.__getitem__)
    agent._idle_read_head_ref = lambda repo: None
    agent._lane_flags = agent._lane_flags.model_copy(update={"max_dev_lag_minutes": 20})
    with caplog.at_level(logging.INFO, logger="deploy_agent.agent"):
        agent._maybe_idle_converge()

    for repository, cause in causes.items():
        assert (
            f"idle converge: head_unreadable (the {repository} dev head could not be "
            f"read: {cause})"
        ) in caplog.text

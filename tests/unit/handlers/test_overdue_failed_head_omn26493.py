# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The overdue dev merge build does not rebuild a head that failed (OMN-26493).

THE RECORD
----------
2026-12-03 on h201: ``agent/overdue-dev-merge-build`` rebuilt omnibase_infra ``827468d2``
three times between 01:27Z and 03:39Z (jobs 0be463c3, 72a2e408, 1479766c), each ending
``failed``. The failed-head rule gated only ``agent/idle-restore`` and ``agent/idle-converge``,
and the overdue decision waits only for a failed job accepted after the merge.

A failed head is judged by the infra head plus the omnimarket tip the failed build staged,
which the job record now keeps (``sibling_refs``). A record with no sibling refs counts as
the same head. A request a lane or the operator signed never reaches ``_request_overdue_builds``.

Select with ``-k failed_head_incident_replay``, ``-k overdue_skips_failed_head``,
``-k overdue_failed_head_ledger_row`` and ``-k signed_request_bypasses_failed_head``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env
from omnibase_infra.nodes.node_deploy_job_reading_effect import (
    runtime_deploy_job_reading as caller,
)
from tests.unit.handlers.test_dev_merge_build_one_request_omn26316 import (
    _SETTINGS,
    _decision,
    _history,
    _Sender,
)

pytestmark = pytest.mark.unit

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "scripts/deploy-agent/tests/unit/fixtures/recorded_jobs_827468d2_omn26493.json"
)
RECORDED = json.loads(FIXTURE.read_text(encoding="utf-8"))
OVERDUE = "agent/overdue-dev-merge-build"


class _Rows:
    """The build decision rows ``_emit`` was asked to write."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def __call__(
        self, repository: str, sha: str, runtime_class: str, now: Any, **cells: Any
    ) -> None:
        self.rows.append({"repository": repository, "sha": sha, **cells})


def _commit(repo: str) -> str:
    return subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    ).stdout.strip()


class _World:
    """An infra clone and an omnimarket clone, the job records, and the sender the check uses."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        for relative in caller._OVERDUE_MODULES:
            caller._load(relative)
        self.sender = _Sender()
        self.rows = _Rows()
        monkeypatch.setattr(caller, "AgentDevMergeSender", lambda *_a: self.sender)
        monkeypatch.setattr(caller, "_TRACKED_HEAD", "HEAD")
        monkeypatch.setattr(caller, "_emit", self.rows)
        (tmp_path / "infra").mkdir()
        (tmp_path / "market").mkdir()
        self.execution, self.shas = _history(tmp_path / "infra")
        market, self.market_shas = _history(tmp_path / "market")
        self.execution._sibling_clone = lambda repository: Path(market.REPO_DIR)
        self.market = market
        self.head = self.shas[-1]

    def seed(self, **overrides: Any) -> list[str]:
        """The recorded failed jobs, rebuilt on this clone's head; the first sibling ref is the market tip."""
        ids = []
        for row in RECORDED["jobs"]:
            text = json.dumps(row["job"]).replace(RECORDED["failed_head"], self.head)
            job = json.loads(text)
            job["sibling_refs"] = overrides.get(
                "sibling_refs", {"omnimarket": self.market_shas[-1]}
            )
            if "sibling_refs" in overrides and overrides["sibling_refs"] is None:
                del job["sibling_refs"]
            path = Path(self.execution.STATE_DIR) / f"{job['correlation_id']}.json"
            path.write_text(json.dumps(job), encoding="utf-8")
            ids.append(job["correlation_id"])
        return ids

    def check(self) -> None:
        caller._request_overdue_builds(
            self.execution,
            _SETTINGS,
            [_decision(self.head)],
            {self.head: "merge (#3)"},
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(tmp_path, monkeypatch)


def test_overdue_skips_failed_head(world: _World) -> None:
    world.seed()
    world.check()
    assert world.sender.commands == []


def test_overdue_skips_failed_head_without_recorded_sibling_refs(world: _World) -> None:
    world.seed(sibling_refs=None)
    world.check()
    assert world.sender.commands == []


def test_overdue_requests_when_the_omnimarket_tip_differs(world: _World) -> None:
    world.seed(sibling_refs={"omnimarket": "d" * 40})
    world.check()
    assert len(world.sender.commands) == 1
    assert world.sender.commands[0].git_ref == world.head
    assert world.rows.rows == []


def test_overdue_requests_when_the_infra_head_differs(world: _World) -> None:
    world.seed()
    subprocess.run(
        [
            "git",
            "-C",
            world.execution.REPO_DIR,
            "commit",
            "--allow-empty",
            "-q",
            "-m",
            "next (#4)",
        ],
        check=True,
        env=scrub_git_location_env(os.environ),
    )
    world.check()
    assert len(world.sender.commands) == 1


def test_overdue_failed_head_ledger_row_names_head_job_and_class(world: _World) -> None:
    ids = world.seed()
    world.check()
    (row,) = world.rows.rows
    assert row["sha"] == world.head
    assert row["result"] == "refused"
    assert row["reason"] == "failed_head"
    assert row["job"] == str(next(i for i in ids if i.startswith("1479766c")))
    assert row["verdict_class"] == "runtime_degraded"


def test_failed_head_incident_replay(world: _World) -> None:
    """Each of the three recorded failures leaves the next overdue request refused."""
    jobs = RECORDED["jobs"]
    for count in range(1, len(jobs) + 1):
        for stale in Path(world.execution.STATE_DIR).glob("*.json"):
            stale.unlink()
        world.seed()
        for extra in sorted(Path(world.execution.STATE_DIR).glob("*.json"))[count:]:
            extra.unlink()
        world.check()
        assert world.sender.commands == [], f"requested again after {count} failure(s)"


def test_signed_request_bypasses_failed_head(world: _World) -> None:
    gate = pytest.importorskip(
        "omnibase_infra.nodes.node_deploy_job_reading_effect.runtime_failed_head_gate"
    )
    world.seed()
    host = SimpleNamespace(
        job_store=SimpleNamespace(state_dir=Path(world.execution.STATE_DIR)),
        _allowed_lanes=frozenset({"dev"}),
        _idle_read_head_ref=lambda repository: (
            world.head if repository == "omnibase_infra" else world.market_shas[-1]
        ),
        _idle_converge_now=lambda: __import__("datetime").datetime.now(
            __import__("datetime").UTC
        ),
    )
    recorded: list[object] = []
    rule = gate.FailedHeadGate(host, lambda found, now: recorded.append(found))
    overdue = SimpleNamespace(requested_by=OVERDUE, correlation_id=uuid4())
    operator = SimpleNamespace(requested_by="operator/lane", correlation_id=uuid4())
    assert rule.refuses(overdue) is True
    assert rule.refuses(operator) is False
    assert len(recorded) == 1

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The required dev-lane receipt is the lab Kubernetes dev lane's (OMN-18145).

Missing, stale and failed receipts each refuse, and a Docker-lane PASS no longer
satisfies the requirement. The receipt is read in the private repository that
writes it; one held anywhere else is not read, and a PASS that lacks a check that
shows the sha ran and answered is not one.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import lab_pass_receipt as lpr
from tests.scripts.ci._lab_pass_fixtures import REPO, SHA_3E4A, SHA_4ACA, receipt

pytestmark = pytest.mark.unit


#: Where the receipts are written. The name is a fixture; the real one is a variable.
WRITER = "example/private-writer"


def _gate(
    monkeypatch: pytest.MonkeyPatch,
    *held: lpr.ModelLabPassReceipt,
    held_in: str = WRITER,
) -> int:
    by_name = {lpr.artifact_name(r.lane, r.sha): (i, r) for i, r in enumerate(held)}

    def listing(repo: str, name: str) -> list[dict[str, Any]]:
        if repo != held_in or name not in by_name:
            return []
        run = {"head_branch": lpr.RECEIPT_BRANCH}
        return [{"id": by_name[name][0], "workflow_run": run}]

    monkeypatch.setattr(lpr, "list_artifacts", listing)
    monkeypatch.setattr(lpr, "download_receipt", lambda _repo, i: held[i])
    return lpr.main(
        [
            "gate",
            "--sha",
            SHA_4ACA,
            "--repo",
            REPO,
            "--require-lane",
            "k8s-dev",
            "--receipt-repo",
            WRITER,
        ]
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *held: lpr.ModelLabPassReceipt,
    held_in: str = WRITER,
) -> tuple[int, str]:
    code = _gate(monkeypatch, *held, held_in=held_in)
    return code, capsys.readouterr().out


def test_k8s_dev_pass_opens_the_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lane = lpr.EnumLabLane.K8S_DEV
    code, text = _run(monkeypatch, capsys, receipt(SHA_4ACA, lane))
    assert code == 0, text


def test_missing_receipt_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    compose = receipt(SHA_4ACA, lpr.EnumLabLane.COMPOSE_DEV)
    code, text = _run(monkeypatch, capsys, compose)
    assert code == 1
    assert "ABSENT" in text


def test_stale_receipt_of_an_older_sha_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, text = _run(monkeypatch, capsys, receipt(SHA_3E4A, lpr.EnumLabLane.K8S_DEV))
    assert code == 1
    assert "ABSENT" in text


def test_failed_receipt_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failed = receipt(SHA_4ACA, lpr.EnumLabLane.K8S_DEV, outcome="fail")
    code, text = _run(monkeypatch, capsys, failed)
    assert code == 1
    assert "FAIL" in text


def test_a_pass_held_in_the_public_repository_is_not_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    held = receipt(SHA_4ACA, lpr.EnumLabLane.K8S_DEV)
    code, text = _run(monkeypatch, capsys, held, held_in=REPO)
    assert code == 1
    assert "ABSENT" in text


@pytest.mark.parametrize("lacking", lpr.REQUIRED_DEV_LANE_CHECKS)
def test_a_pass_that_lacks_a_proof_check_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], lacking: str
) -> None:
    whole = receipt(SHA_4ACA, lpr.EnumLabLane.K8S_DEV)
    thin = lpr.build_receipt(
        sha=whole.sha,
        lane=whole.lane,
        started_at=whole.started_at,
        finished_at=whole.finished_at,
        checks=[check for check in whole.checks if check.name != lacking],
        agent_command_id=None,
    )
    code, text = _run(monkeypatch, capsys, thin)
    assert code == 1
    assert lacking in text
    assert "UNREADABLE" in text


def test_the_writer_re_runs_a_refused_delivery_only_on_its_own_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)
    run = lpr.ModelDeliveryRun(
        run_id=7,
        created_at=now,
        status="completed",
        conclusion="failure",
        run_attempt=1,
        verdict={
            "run_id": 7,
            "run_attempt": 1,
            "subject": SHA_4ACA,
            "token": "ABSENT",
            "first_read_at": now.isoformat(),
        },
    )
    posted: list[str] = []
    monkeypatch.setattr(lpr, "read_delivery_runs", lambda *_a: [run])
    monkeypatch.setattr(lpr, "_gh_api_post", posted.append)
    held = receipt(SHA_4ACA, lpr.EnumLabLane.K8S_DEV)
    monkeypatch.setattr(lpr, "download_receipt", lambda _repo, _i: held)
    for held_in, expected in ((REPO, []), (WRITER, [f"repos/{REPO}/actions/runs/7"])):
        monkeypatch.setattr(
            lpr,
            "list_artifacts",
            lambda repo, _name, here=held_in: (
                [{"id": 0, "workflow_run": {"head_branch": lpr.RECEIPT_BRANCH}}]
                if repo == here
                else []
            ),
        )
        code = lpr.rerun_refused_deliveries(
            REPO,
            [SHA_4ACA],
            workflow="deliver-dev-candidate-to-staging.yml",
            branch="dev",
            bound_seconds=14400,
            out=io.StringIO(),
            now=lambda: now,
            receipt_repo=WRITER,
        )
        assert code == 0
        assert [path.rsplit("/", 1)[0] for path in posted] == expected


def test_proof_subject_names_the_commit_the_gate_asks_for(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The writer keys its receipt by the gate's own rule, never by a second one."""
    monkeypatch.setattr(
        lpr,
        "resolve_required_subject_from_clone",
        lambda sha, *_a: (SHA_3E4A, f"{SHA_3E4A}, the ancestor of {sha}"),
    )
    code = lpr.main(
        [
            "proof-subject",
            "--sha",
            SHA_4ACA,
            "--clone",
            ".",
            "--runtime-path-validator",
            "validator.py",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.strip() == SHA_3E4A


@pytest.mark.parametrize(("branch", "passes"), [("main", True), ("a-branch", False)])
def test_only_the_writers_default_branch_is_read(
    monkeypatch: pytest.MonkeyPatch, branch: str, passes: bool
) -> None:
    """A pull request of the private repository can run the writer; it cannot admit."""
    held = receipt(SHA_4ACA, lpr.EnumLabLane.K8S_DEV)
    row = {"id": 0, "workflow_run": {"head_branch": branch}}
    monkeypatch.setattr(lpr, "list_artifacts", lambda _repo, _name: [row])
    monkeypatch.setattr(lpr, "download_receipt", lambda _repo, _i: held)
    read = lpr.read_dev_lane(REPO, SHA_4ACA, receipt_repo=WRITER)
    assert read.passed is passes
    assert read.kind == ("receipt" if passes else "absent")


def _gate_steps() -> dict[str, dict[str, Any]]:
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load(
        (root / ".github/workflows/deliver-dev-candidate-to-staging.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = workflow["jobs"]["lab-pass-gate"]["steps"]
    return {str(s.get("id")): s for s in steps if s.get("id")}


def test_delivery_workflow_requires_k8s_dev_read_in_the_private_repository() -> None:
    steps = _gate_steps()
    gate = steps["own-sha-gate"]
    assert "if" not in gate
    assert "--require-lane k8s-dev" in gate["run"]
    assert '--receipt-repo "OmniNode-ai/${RECEIPT_REPO}"' in gate["run"]
    assert gate["env"]["RECEIPT_REPO"] == "${{ steps.d11-repo.outputs.name }}"
    assert lpr.EnumLabLane.COMPOSE_DEV.value not in gate["run"]


def test_the_receipt_token_can_only_read() -> None:
    steps = _gate_steps()
    token = steps["receipt-token"]
    assert "if" not in token
    granted = {k: v for k, v in token["with"].items() if k.startswith("permission-")}
    assert granted == {
        "permission-actions": "read",
        "permission-pull-requests": "read",
    }
    assert steps["own-sha-gate"]["env"]["GH_TOKEN"] == (
        "${{ steps.receipt-token.outputs.token }}"
    )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The required dev-lane receipt is the lab Kubernetes dev lane's (OMN-18145).

Missing, stale and failed receipts each refuse, and a compose-dev PASS no longer
satisfies the requirement.
"""

from __future__ import annotations

from typing import Any

import pytest

from scripts.ci import lab_pass_receipt as lpr
from tests.scripts.ci._lab_pass_fixtures import REPO, SHA_3E4A, SHA_4ACA, receipt

pytestmark = pytest.mark.unit


def _gate(monkeypatch: pytest.MonkeyPatch, *held: lpr.ModelLabPassReceipt) -> int:
    by_name = {lpr.artifact_name(r.lane, r.sha): (i, r) for i, r in enumerate(held)}

    def listing(_repo: str, name: str) -> list[dict[str, Any]]:
        return [{"id": by_name[name][0]}] if name in by_name else []

    monkeypatch.setattr(lpr, "list_artifacts", listing)
    monkeypatch.setattr(lpr, "download_receipt", lambda _repo, i: held[i])
    return lpr.main(
        ["gate", "--sha", SHA_4ACA, "--repo", REPO, "--require-lane", "k8s-dev"]
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *held: lpr.ModelLabPassReceipt,
) -> tuple[int, str]:
    code = _gate(monkeypatch, *held)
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


def test_delivery_workflow_and_release_train_require_k8s_dev() -> None:
    from pathlib import Path

    from scripts.ci import release_train

    root = Path(__file__).resolve().parents[2]
    workflow = (
        root / ".github/workflows/deliver-dev-candidate-to-staging.yml"
    ).read_text(encoding="utf-8")
    assert "--require-lane k8s-dev" in workflow
    assert "--require-lane compose-dev" not in workflow
    lanes = release_train.lab_evidence_lanes(
        release_train.EnumLabEvidence.COMPOSE_DEV, "omnibase_infra"
    )
    assert [lane.value for lane in lanes] == ["k8s-dev"]

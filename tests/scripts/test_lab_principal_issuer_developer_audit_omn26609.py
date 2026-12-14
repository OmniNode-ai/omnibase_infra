# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26609: the grant audit timer reads the developer role, not only machine.

omnibase_infra#6688 declared a produce grant on the work-ledger point-query topic, but the
dev broker never received it and the timer, which audited only role machine, stayed green
while five lanes could not push. The audit unit now runs ``--role developer`` as well and a
missing developer grant fails it naming the grant. The broker is a fake.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import lab_principal_issuer as lpi
from tests.scripts.test_lab_principal_issuer_machine_role_omn21622 import (
    DEVELOPER_ROW,
    GRANTS,
    MACHINE_ROW,
    UNIT,
    FakeBroker,
    _listing,
    _overlay,
)

pytestmark = pytest.mark.unit

POINT_QUERY = "onex.cmd.omnimarket.work-ledger-point-query-requested.v1"


def _audit_developer(
    tmp_path: Path, broker: FakeBroker, monkeypatch: pytest.MonkeyPatch
) -> int:
    monkeypatch.setattr(lpi, "ContainerBroker", lambda name: broker)
    return lpi.main(
        [
            "audit-grants",
            "--grants",
            str(GRANTS),
            "--ledger",
            str(tmp_path / "issuances.jsonl"),
            "--overlay",
            str(_overlay(tmp_path, MACHINE_ROW, DEVELOPER_ROW)),
            "--role",
            "developer",
            "--rpk-container",
            "issuer",
        ]
    )


def test_a_developer_missing_the_point_query_grant_fails_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    principal = DEVELOPER_ROW["principal"]
    full = _listing(principal)
    kept = [ln for ln in full.splitlines() if POINT_QUERY not in ln]
    assert len(kept) < len(full.splitlines())
    broker = FakeBroker({principal: "\n".join(kept) + "\n"})
    assert _audit_developer(tmp_path, broker, monkeypatch) == 1
    out = capsys.readouterr().out.splitlines()
    assert any(
        ln.startswith(f"MISSING {principal} topic literal {POINT_QUERY}") for ln in out
    )
    assert broker.asked == [principal]


def test_a_developer_holding_every_grant_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    principal = DEVELOPER_ROW["principal"]
    assert (
        _audit_developer(
            tmp_path, FakeBroker({principal: _listing(principal)}), monkeypatch
        )
        == 0
    )


def test_the_audit_unit_audits_both_roles_and_fails_if_either_drifts() -> None:
    (exec_start,) = [
        ln for ln in UNIT.read_text().splitlines() if ln.startswith("ExecStart=")
    ]
    assert "--role machine" in exec_start
    assert "--role developer" in exec_start
    assert "exit $rc" in exec_start

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Committed TLC evidence for the ledger bus append model (OMN-20537).

The model (ledger_seq assigned under the ledger lock, the serve's row event
before its receipt, a crash in every gap, a writer spool that replays under
the same request id, a relay of row events per principal, and the guard's view
of prior rows) passes in its three adopted configurations, and every control
fails on its named property. run_ledger_bus_append_model.py writes the digest of the spec and of
each cfg into every result and compares the outcome with expected_results.txt.

Property (meaning)                               Kind       Control that must break it
SeqGapless (seq has no hole)                     invariant  seq_outside_lock, two_appenders is the positive control
NoDuplicateRow (one row per request)             invariant  spool_new_id, no_dedup
SeqMatchesEventOrder (events in seq order)       invariant  relay_per_principal_seq
PrincipalInterleavingSerial (ledger order)       invariant  relay_per_principal_order
GuardSeesAllPriorRows (guard view is complete)   invariant  guard_lagging
EveryAcceptedRowProjected (row reaches the log)  temporal   receipt_first_no_republish

To regenerate results/ on a lab host run
``TLA2TOOLS_JAR=/path/tla2tools.jar python3 -I tests/unit/formal/run_ledger_bus_append_model.py``; it exits 1 when any outcome
differs from expected_results.txt.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parents[3] / "formal" / "ledger_bus_append"
RESULTS = MODEL_DIR / "results"

NO_ERROR = "Model checking completed. No error has been found."
TEMPORAL = "Error: Temporal properties were violated."

NAMED_CONTROLS = {
    "guard_lagging": "violated:GuardSeesAllPriorRows",
    "relay_per_principal_order": "violated:PrincipalInterleavingSerial",
    "relay_per_principal_seq": "violated:SeqMatchesEventOrder",
    "receipt_first_no_republish": "violated:EveryAcceptedRowProjected",
    "seq_outside_lock": "violated:SeqGapless",
    "spool_new_id": "violated:NoDuplicateRow",
}
ADOPTED = ("adopted", "adopted_refused", "adopted_two_crashes")


def _expected() -> dict[str, str]:
    pairs = (
        line.split()
        for line in (MODEL_DIR / "expected_results.txt").read_text().splitlines()
        if line.strip()
    )
    return dict(pairs)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result(name: str) -> str:
    return (RESULTS / f"{name}.out").read_text()


@pytest.mark.unit
def test_expected_results_cover_every_cfg() -> None:
    stems = {p.stem for p in (MODEL_DIR / "cfg").glob("*.cfg")}
    assert set(_expected()) == stems
    assert {p.stem for p in RESULTS.glob("*.out")} == stems


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(_expected()))
def test_result_binds_to_current_model_and_cfg(name: str) -> None:
    out = _result(name)
    assert f"model_sha256={_sha(MODEL_DIR / 'LedgerBusAppend.tla')}" in out
    assert f"cfg_sha256={_sha(MODEL_DIR / 'cfg' / f'{name}.cfg')}" in out


@pytest.mark.unit
@pytest.mark.parametrize(("name", "outcome"), sorted(_expected().items()))
def test_outcome_is_the_expected_one(name: str, outcome: str) -> None:
    out = _result(name)
    if outcome == "pass":
        assert NO_ERROR in out
        assert "0 states left on queue." in out
    elif outcome == "violated:temporal":
        assert TEMPORAL in out
        assert NO_ERROR not in out
    else:
        prop = outcome.removeprefix("violated:")
        assert (
            f"Error: Invariant {prop} is violated." in out
            or f"Error: Temporal property {prop} was violated." in out
        )
        assert NO_ERROR not in out


@pytest.mark.unit
def test_named_controls_and_adopted_configs_are_declared() -> None:
    expected = _expected()
    for name, outcome in NAMED_CONTROLS.items():
        assert expected[name] == outcome
    for name in ADOPTED:
        assert expected[name] == "pass"


@pytest.mark.unit
@pytest.mark.parametrize("name", ADOPTED)
def test_adopted_configs_check_the_l9_invariants(name: str) -> None:
    cfg = (MODEL_DIR / "cfg" / f"{name}.cfg").read_text()
    for invariant in (
        "SeqMatchesEventOrder",
        "PrincipalInterleavingSerial",
        "GuardSeesAllPriorRows",
    ):
        assert invariant in cfg

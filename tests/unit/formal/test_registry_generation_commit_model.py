# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Committed TLC evidence for the registry generation commit model (OMN-26842, AC3, AC5).

The model passes ListedFromCommitted, SealedMatchesAnnounced and the three action
properties, each mutation fails its named property, and a design-review verdict
is recorded, against the content digest of the spec and cfg files.

To regenerate results/, for each cfg run
``java -cp tla2tools.jar tlc2.TLC -config <cfg> -workers 4 RegistryGenerationCommit.tla``
in formal/registry_generation_commit into results/<cfg stem>.out, then write the
sha256 of the spec then the cfg files in sorted order to results/model.sha256.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

MODEL_DIR = (
    Path(__file__).resolve().parents[3] / "formal" / "registry_generation_commit"
)
RESULTS = MODEL_DIR / "results"
SPEC = "RegistryGenerationCommit.tla"

EXPECTED_VIOLATIONS = {
    "mut_no_stage": "Action property RowsChangeOnlyAtCommit is violated.",
    "mut_no_digest": "Invariant ListedFromCommitted is violated.",
    "mut_stale_commit": "Action property CommittedMonotonic is violated.",
    "mut_outside_roster": "Invariant SealedMatchesAnnounced is violated.",
}


def _digest() -> str:
    h = hashlib.sha256()
    h.update((MODEL_DIR / SPEC).read_bytes())
    for cfg in sorted(MODEL_DIR.glob("*.cfg")):
        h.update(cfg.read_bytes())
    return h.hexdigest()


@pytest.mark.unit
def test_results_bind_to_current_model_digest() -> None:
    assert (RESULTS / "model.sha256").read_text().strip() == _digest()


@pytest.mark.unit
def test_model_holds_every_property_and_reports_its_state_count() -> None:
    out = (RESULTS / "Model.out").read_text()
    assert "Model checking completed. No error has been found." in out
    assert "0 states left on queue." in out
    match = re.search(r"(\d+) distinct states found", out.split("Model checking")[1])
    assert match is not None
    assert int(match.group(1)) == 66065


@pytest.mark.unit
@pytest.mark.parametrize(("name", "message"), sorted(EXPECTED_VIOLATIONS.items()))
def test_each_mutation_fails_its_property(name: str, message: str) -> None:
    out = (RESULTS / f"{name}.out").read_text()
    assert f"Error: {message}" in out
    assert "No error has been found" not in out


@pytest.mark.unit
def test_every_cfg_has_a_recorded_result() -> None:
    cfgs = {p.stem for p in MODEL_DIR.glob("*.cfg")}
    assert cfgs == {"Model"} | set(EXPECTED_VIOLATIONS)
    for name in cfgs:
        assert (RESULTS / f"{name}.out").is_file()


@pytest.mark.unit
def test_design_review_verdict_recorded() -> None:
    text = (RESULTS / "design_review_verdict.txt").read_text()
    assert text.splitlines()[0].startswith("# Design-review verdict")
    assert "OMN-26842" in text

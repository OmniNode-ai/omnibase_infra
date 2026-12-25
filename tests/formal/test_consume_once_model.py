# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""TLC evidence for once-only handling on the contract-node path (OMN-28286).

The configurations of the two designs under each way of reading pass the
properties they keep, each expected violation and each mutant fails the one
property it is named for, the witness is reached, and the verdict is recorded,
against the content digest of the spec and cfg files. The cfgs with a failing
handler, publish or store (AC6) are the ``raises_and_redelivers`` cases.

Where ``TLA2TOOLS_JAR`` names tla2tools.jar and ``java`` is on PATH, each config
is run through TLC here and the assertions read that run. Everywhere else they
read the committed ``results/<cfg stem>.out``, which the digest test ties to the
spec and cfgs as they stand. To regenerate ``results/``::

    TLA2TOOLS_JAR=/path/to/tla2tools.jar \
        python tests/formal/test_consume_once_model.py --regenerate
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parents[2] / "formal" / "consume_once"
RESULTS = MODEL_DIR / "results"
SPEC = "ConsumeOnce.tla"

WAYS = ("serial", "concurrent", "moves", "partitions")
SAFETY = ("OnceNoFault", "NoLoss", "NoDrop", "NoSecondWrite", "NoRunAfterCommit")

#: Design and way of reading -> the properties the design does not keep there.
FAILS: dict[str, tuple[str, ...]] = {
    "a_serial": ("NoSecondWrite",),
    "a_concurrent": ("OnceNoFault", "NoSecondWrite", "NoRunAfterCommit"),
    "a_moves": ("NoSecondWrite", "NoRunAfterCommit"),
    "a_partitions": ("OnceNoFault", "NoSecondWrite", "NoRunAfterCommit"),
    "b_serial": (),
    "b_concurrent": ("NoLoss", "NoRunAfterCommit"),
    "b_moves": ("NoRunAfterCommit",),
    "b_partitions": ("NoLoss", "NoRunAfterCommit"),
}

#: Broken variant -> the property it must violate.
MUTANTS = {
    "mut_no_mark": "OnceNoFault",
    "mut_mark_first": "NoLoss",
    "mut_id_without_cause": "OnceNoFault",
    "mut_topic_key": "NoLoss",
    "mut_late_mark": "NoRunAfterCommit",
}

PASSING = (
    *FAILS,
    *(f"{name}_live" for name in FAILS),
    "b_serial_acting_only",
    "b_partitions_acting_only",
)
EXPECTED_VIOLATIONS = {
    **{f"{name}_fails_{prop}": prop for name, bad in FAILS.items() for prop in bad},
    **MUTANTS,
    "wit_copy_skipped": "NoCopySkipped",
}

#: Cfgs with failures switched on (AC6) that pass every property they list.
FAILURE_PASSING = (
    "f_serial",
    "f_concurrent",
    "f_concurrent_live",
    "f_moves",
    "f_partitions",
    "f_partitions_live",
    "f_acting_only",
    "f_two_steps",
    "f_safe_raises",
    "f_unsafe_raises_after",
    "f_unsafe_raises_before",
    "f_publish_fails",
    "f_copy_between_tries",
    "f_boundary_ack",
    "f_store_hold",
    "f_store_down_hold",
    "f_store_fail",
    "f_finish_unwritten_commit",
    "f_finish_unwritten_fail",
)

#: Cfg with failures on -> the property it must violate: what a rule costs, what
#: a wrong rule loses, and the broken variants.
FAILURE_VIOLATIONS = {
    "f_safe_raises_fails_NoRaisedHandled": "NoRaisedHandled",
    "f_safe_raises_fails_NoDeadLetter": "NoDeadLetter",
    "f_unsafe_raises_after_fails_NoDeadAfterWrite": "NoDeadAfterWrite",
    "f_unsafe_raises_before_fails_NoDeadUnwritten": "NoDeadUnwritten",
    "f_publish_fails_fails_NoDeadAfterWrite": "NoDeadAfterWrite",
    "f_copy_between_tries_fails_NoCopySkippedThenDead": "NoCopySkippedThenDead",
    "f_copy_between_tries_fails_NoLoss": "NoLoss",
    "f_boundary_drop_fails_NoDrop": "NoDrop",
    "f_store_down_hold_fails_AllSettled": "AllSettled",
    "f_store_fail_fails_NoDeadUnwritten": "NoDeadUnwritten",
    "f_store_open_fails_NoSecondWrite": "NoSecondWrite",
    "f_finish_unwritten_fail_fails_NoDeadHandled": "NoDeadHandled",
    "mut_clear_on_raise": "NoSecondWrite",
    "mut_no_recheck": "NoSecondWrite",
    "mut_limit_no_dead_letter": "NoDrop",
    "mut_store_error_is_unseen": "NoSecondWrite",
}

#: Way of reading -> the cfg that checks AllSettled there with failures on.
FAILURE_LIVENESS = {
    "serial": "f_serial",
    "concurrent": "f_concurrent_live",
    "moves": "f_moves",
    "partitions": "f_partitions_live",
}


def _digest() -> str:
    h = hashlib.sha256()
    h.update((MODEL_DIR / SPEC).read_bytes())
    for cfg in sorted(MODEL_DIR.glob("*.cfg")):
        h.update(cfg.read_bytes())
    return h.hexdigest()


def _jar() -> str | None:
    jar = os.environ.get("TLA2TOOLS_JAR")
    if jar and Path(jar).is_file() and shutil.which("java"):
        return jar
    return None


def _run_tlc(jar: str, cfg_stem: str) -> str:
    """Run TLC on a copy of the model, so its trace files never land in the tree."""
    with tempfile.TemporaryDirectory() as work:
        for src in [MODEL_DIR / SPEC, *MODEL_DIR.glob("*.cfg")]:
            shutil.copy(src, work)
        proc = subprocess.run(
            [
                "java",
                "-XX:+UseParallelGC",
                "-cp",
                jar,
                "tlc2.TLC",
                "-noGenerateSpecTE",
                "-config",
                f"{cfg_stem}.cfg",
                "-workers",
                "4",
                "-metadir",
                str(Path(work) / "states"),
                SPEC,
            ],
            cwd=work,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
    return proc.stdout + proc.stderr


@functools.cache
def _output(cfg_stem: str) -> str:
    """TLC's output for one cfg: a live run where Java is present, else the record."""
    jar = _jar()
    if jar is not None:
        return _run_tlc(jar, cfg_stem)
    return (RESULTS / f"{cfg_stem}.out").read_text()


def _cfg_invariants(cfg_stem: str) -> list[str]:
    text = (MODEL_DIR / f"{cfg_stem}.cfg").read_text()
    block = re.search(r"^INVARIANTS[ \t]*\n((?:[ \t]+\w+[ \t]*(?:\n|\Z))+)", text, re.M)
    assert block is not None, f"{cfg_stem}.cfg lists no INVARIANTS"
    return block.group(1).split()


@pytest.mark.unit
def test_results_bind_to_current_model_digest() -> None:
    assert (RESULTS / "model.sha256").read_text().strip() == _digest()


@pytest.mark.unit
@pytest.mark.timeout(660)
@pytest.mark.parametrize("name", PASSING)
def test_passing_configs_hold(name: str) -> None:
    out = _output(name)
    assert "Model checking completed. No error has been found." in out
    assert "0 states left on queue." in out


@pytest.mark.unit
@pytest.mark.timeout(660)
@pytest.mark.parametrize(("name", "prop"), sorted(EXPECTED_VIOLATIONS.items()))
def test_each_expected_violation_names_its_property(name: str, prop: str) -> None:
    out = _output(name)
    assert f"Error: Invariant {prop} is violated." in out
    assert "No error has been found" not in out


@pytest.mark.unit
def test_every_cfg_has_a_recorded_result() -> None:
    cfgs = {p.stem for p in MODEL_DIR.glob("*.cfg")}
    assert cfgs == (
        set(PASSING)
        | set(EXPECTED_VIOLATIONS)
        | set(FAILURE_PASSING)
        | set(FAILURE_VIOLATIONS)
    )
    for name in cfgs:
        assert (RESULTS / f"{name}.out").is_file()


@pytest.mark.unit
@pytest.mark.parametrize("name", sorted(FAILS))
def test_each_property_is_checked_as_holding_or_failing(name: str) -> None:
    """No property is left out of a design's way of reading."""
    held = set(_cfg_invariants(name)) - {"TypeOK"}
    assert held.isdisjoint(FAILS[name])
    assert held | set(FAILS[name]) == set(SAFETY)
    assert "PROPERTIES\n    AllSettled" in (MODEL_DIR / f"{name}_live.cfg").read_text()


@pytest.mark.unit
def test_verdict_recorded() -> None:
    verdict = RESULTS / "design_review_verdict.txt"
    assert verdict.is_file()
    assert "OMN-28286" in verdict.read_text()


@pytest.mark.unit
@pytest.mark.timeout(660)
@pytest.mark.parametrize("name", FAILURE_PASSING)
def test_raises_and_redelivers_configs_hold(name: str) -> None:
    out = _output(name)
    assert "Model checking completed. No error has been found." in out
    assert "0 states left on queue." in out


@pytest.mark.unit
@pytest.mark.timeout(660)
@pytest.mark.parametrize(("name", "prop"), sorted(FAILURE_VIOLATIONS.items()))
def test_raises_and_redelivers_violation_names_its_property(
    name: str, prop: str
) -> None:
    out = _output(name)
    if prop == "AllSettled":
        assert "Temporal property AllSettled was violated." in out
    else:
        assert f"Error: Invariant {prop} is violated." in out
    assert "No error has been found" not in out


@pytest.mark.unit
@pytest.mark.parametrize("way", WAYS)
def test_raises_and_redelivers_keeps_what_b_keeps_without_failures(way: str) -> None:
    """Design B is checked for every property it keeps without failures."""
    kept = set(SAFETY) - set(FAILS[f"b_{way}"])
    assert kept <= set(_cfg_invariants(f"f_{way}"))
    live = (MODEL_DIR / f"{FAILURE_LIVENESS[way]}.cfg").read_text()
    assert "PROPERTIES\n    AllSettled" in live
    cfg = (MODEL_DIR / f"f_{way}.cfg").read_text()
    for switched_on in ('RAISEAT = {"before", "after"}', "MAXPUB = 1", "MAXREAD = 1"):
        assert switched_on in cfg


@pytest.mark.unit
def test_raises_and_redelivers_is_modelled() -> None:
    """The spec no longer lists a raising handler among what it leaves out."""
    text = (MODEL_DIR / SPEC).read_text()
    left_out = re.search(r"Not modelled:(.*?)EXTENDS", text, re.DOTALL)
    assert left_out is not None
    assert "handler that raises" not in left_out.group(1)
    for constant in ("BOUNDARY", "ONSTORE", "ONMARK", "RAISERS", "LIMIT"):
        assert re.search(rf"^\s+.*\b{constant}\b", text, re.M) is not None


def _regenerate() -> int:
    jar = os.environ.get("TLA2TOOLS_JAR")
    if not jar or not shutil.which("java"):
        print(
            "set TLA2TOOLS_JAR to tla2tools.jar and put java on PATH", file=sys.stderr
        )
        return 2
    RESULTS.mkdir(exist_ok=True)
    for cfg in sorted(MODEL_DIR.glob("*.cfg")):
        out = _run_tlc(jar, cfg.stem)
        (RESULTS / f"{cfg.stem}.out").write_text(out)
        print(f"{cfg.name}: {out.strip().splitlines()[-1] if out.strip() else ''}")
    (RESULTS / "model.sha256").write_text(_digest() + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(_regenerate() if "--regenerate" in sys.argv else 2)

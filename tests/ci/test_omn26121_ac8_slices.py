# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""The three slices of the OMN-26121 AC8 env check cover every test of the two files exactly once."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contracts" / "OMN-26121.yaml"
SLICE_PREFIX = "dod-omn26121-ac8-env-"
FILES = [
    "scripts/deploy-agent/tests/unit/test_llm_endpoint_env_compose_omn24025.py",
    "scripts/deploy-agent/tests/unit/test_stability_refresh_llm_endpoint_env_omn24119.py",
]


def _slice_expressions(contract: dict) -> dict[str, str]:
    """Map each slice id to the -k expression its check passes to pytest."""
    found: dict[str, str] = {}
    for item in contract["dod_evidence"]:
        if not item["id"].startswith(SLICE_PREFIX):
            continue
        (check,) = item["checks"]
        argv = shlex.split(check["check_value"])
        found[item["id"]] = argv[argv.index("-k") + 1]
    return found


def _uncovered_or_repeated(
    selected: dict[str, set[str]], everything: set[str]
) -> tuple[set[str], set[str]]:
    covered = [test for tests in selected.values() for test in tests]
    repeated = {test for test in covered if covered.count(test) > 1}
    return everything - set(covered), repeated


def _collect(expression: str | None) -> set[str]:
    argv = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-n", "0"]
    argv += ["--no-cov", "-p", "no:cacheprovider", *FILES]
    if expression is not None:
        argv += ["-k", expression]
    done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    return {line for line in done.stdout.splitlines() if "::" in line}


def test_a_dropped_or_repeated_test_is_found() -> None:
    everything = {"a", "b", "c"}
    assert _uncovered_or_repeated({"x": {"a"}, "y": {"a", "b"}}, everything) == (
        {"c"},
        {"a"},
    )


def test_the_slices_cover_every_env_test_exactly_once() -> None:
    expressions = _slice_expressions(yaml.safe_load(CONTRACT.read_text()))
    assert len(expressions) == 3, expressions
    selected = {item: _collect(expr) for item, expr in expressions.items()}
    assert all(selected.values()), {i: len(t) for i, t in selected.items()}
    uncovered, repeated = _uncovered_or_repeated(selected, _collect(None))
    assert not uncovered, uncovered
    assert not repeated, repeated

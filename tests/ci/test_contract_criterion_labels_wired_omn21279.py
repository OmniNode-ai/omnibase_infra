# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Checks that run in one test split only are wired into that split.

OMN-21279: omnibase_infra#5370 repeated criterion label AC7 that
omnibase_infra#5365 had already merged; Git merged the two contract files with
no text conflict, the PR runs stayed green, and the merge-queue full suite
removed the PR three times. The change-aware selector does not pick
``tests/scripts/`` for a ``contracts/`` change, so the check only ran in the
full suite. Running it by name in one split makes such a PR red on its own run.

OMN-23145: the named steps of OMN-18488, OMN-18276, OMN-19311 and OMN-18496
ran in every split of the matrix, although once is enough.

The assertions below hold each of these files to exactly one blocking step of
the ``test-parallel`` job of ``.github/workflows/ci.yml``, run only when
``matrix.split == 1``. That job's result feeds "CI Summary" through
"CI Tests Gate".
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = [pytest.mark.unit]

_ROOT = Path(__file__).resolve().parents[2]
_CI_WORKFLOW = ".github/workflows/ci.yml"
_JOB_NAME = "test-parallel"
_CHECK_FILES = (
    "tests/scripts/ci/test_contract_criterion_labels_distinct_omn17427.py",
    "tests/scripts/ci/test_lab_pass_criterion_bindings_omn18488.py",
    "tests/scripts/ci/test_persistent_lab_receipt_omn18276.py",
    "tests/ci/test_workflow_verdict_omn_d11.py",
    "tests/scripts/test_deploy_runtime_cloud_gate_omn18496.py",
)


@pytest.fixture
def workflow() -> dict[str, Any]:
    text = (_ROOT / _CI_WORKFLOW).read_text(encoding="utf-8")
    return cast("dict[str, Any]", yaml.safe_load(text))


def _steps_naming_the_check(
    workflow: dict[str, Any], check_file: str
) -> list[dict[str, Any]]:
    return [
        step
        for step in workflow["jobs"][_JOB_NAME]["steps"]
        if check_file in str(step.get("run", ""))
    ]


def _assert_split_1_wiring(workflow: dict[str, Any], check_file: str) -> None:
    named = _steps_naming_the_check(workflow, check_file)
    assert len(named) == 1, (
        f"{_CI_WORKFLOW} job {_JOB_NAME!r} names {check_file!r} in "
        f"{len(named)} steps; expected exactly one"
    )
    (step,) = named
    assert len(step["run"].strip().splitlines()) == 1
    command = shlex.split(step["run"])
    if command[:3] == ["uv", "run", "--frozen"]:
        command = command[3:]
    assert command[:2] == ["pytest", check_file]
    # Only reporting options: selection, collection, early exit and shell
    # commands must never turn this into a partial or non-blocking check.
    assert all(argument in {"-q", "--no-cov"} for argument in command[2:])

    condition = str(step.get("if", "")).strip()
    condition = condition.removeprefix("${{").removesuffix("}}")
    assert re.sub(r"[\s'\"]", "", condition) == "matrix.split==1"

    job = workflow["jobs"][_JOB_NAME]
    for scope in (job, step):
        value = scope.get("continue-on-error", False)
        assert value is False or value == "false"
    assert "shell" not in step
    for scope in (workflow, job):
        assert "shell" not in scope.get("defaults", {}).get("run", {})


@pytest.mark.parametrize("check_file", _CHECK_FILES)
def test_exactly_one_step_runs_the_check_blocking_in_split_1(
    workflow: dict[str, Any], check_file: str
) -> None:
    _assert_split_1_wiring(workflow, check_file)


@pytest.mark.parametrize("check_file", _CHECK_FILES)
@pytest.mark.parametrize(
    ("target", "changes"),
    [
        pytest.param("step", {"run": "echo {f}"}, id="echo-only"),
        *[
            pytest.param("step", {"run": f"pytest {{f}} {flag}"}, id=flag)
            for flag in (
                "--co",
                "--collect-only",
                "-k 'not contract'",
                "--deselect={f}",
                "--ignore={f}",
                "-m 'not unit'",
                "-x",
                "--maxfail=1",
                "--lf",
            )
        ],
        *[
            pytest.param("step", {"run": command}, id=name)
            for name, command in (
                ("or-true", "pytest {f} || true"),
                ("semicolon", "pytest {f}; true"),
                ("and-chain", "true && pytest {f}"),
                ("set-plus-e", "set +e\npytest {f}\ntrue"),
                ("second-command", "pytest {f}\ntrue"),
                ("newline-between-arguments", "pytest\n{f} -q"),
            )
        ],
        pytest.param("job", {"continue-on-error": True}, id="job-nonblocking"),
        pytest.param("job", {"continue-on-error": "true"}, id="job-string-true"),
        pytest.param("step", {"continue-on-error": True}, id="step-nonblocking"),
        pytest.param("step", {"continue-on-error": "true"}, id="step-string-true"),
        pytest.param("step", {"shell": "bash {0}"}, id="step-shell"),
        pytest.param(
            "job", {"defaults": {"run": {"shell": "bash {0}"}}}, id="job-shell"
        ),
        pytest.param(
            "workflow",
            {"defaults": {"run": {"shell": "bash {0}"}}},
            id="workflow-shell",
        ),
        pytest.param("step", {"if": "matrix.split == 2"}, id="wrong-split"),
        pytest.param("step", {"if": "always()"}, id="wrong-condition"),
        pytest.param("step", {"__delete__": "if"}, id="no-condition"),
    ],
)
def test_broken_wiring_is_rejected(
    workflow: dict[str, Any], check_file: str, target: str, changes: dict[str, Any]
) -> None:
    job = workflow["jobs"][_JOB_NAME]
    (step,) = _steps_naming_the_check(workflow, check_file)
    scope = {"workflow": workflow, "job": job, "step": step}[target]
    if "__delete__" in changes:
        scope.pop(changes["__delete__"], None)
    else:
        scope.update(
            {
                key: value.format(f=check_file)
                if isinstance(value, str) and "{f}" in value
                else value
                for key, value in changes.items()
            }
        )
    with pytest.raises(AssertionError):
        _assert_split_1_wiring(workflow, check_file)


@pytest.mark.parametrize("check_file", _CHECK_FILES)
@pytest.mark.parametrize(
    "condition",
    [
        "matrix.split == 1",
        "${{ matrix.split == 1 }}",
        "matrix.split == '1'",
        '${{ matrix.split == "1" }}',
        "  matrix.split   ==  1  ",
    ],
)
def test_equivalent_split_1_conditions_are_accepted(
    workflow: dict[str, Any], check_file: str, condition: str
) -> None:
    (step,) = _steps_naming_the_check(workflow, check_file)
    step["if"] = condition
    _assert_split_1_wiring(workflow, check_file)


@pytest.mark.parametrize("check_file", _CHECK_FILES)
@pytest.mark.parametrize("target", ["job", "step"])
@pytest.mark.parametrize("value", [False, "false"])
def test_explicitly_blocking_wiring_is_accepted(
    workflow: dict[str, Any], check_file: str, target: str, value: bool | str
) -> None:
    job = workflow["jobs"][_JOB_NAME]
    (step,) = _steps_naming_the_check(workflow, check_file)
    {"job": job, "step": step}[target]["continue-on-error"] = value
    _assert_split_1_wiring(workflow, check_file)


@pytest.mark.parametrize("check_file", _CHECK_FILES)
def test_the_named_check_file_exists(check_file: str) -> None:
    assert (_ROOT / check_file).is_file()

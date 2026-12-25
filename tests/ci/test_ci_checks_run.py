# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A workflow step that names a module without an entry block checks nothing (OMN-28352).

``python -m <module>`` on such a module imports it, prints nothing and exits 0.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]

_WORKFLOW_STEPS: tuple[tuple[str, str, str], ...] = (
    (
        "canonical-inference-gate.yml",
        "canonical-inference-gate",
        "Run canonical-inference gate (full-repo, against frozen baseline)",
    ),
    (
        "ci.yml",
        "validate-validator-requirements",
        "Enforce validator-requirements.yaml",
    ),
    (
        "validate-validator-requirements.yml",
        "validate-validator-requirements",
        "Enforce validator-requirements.yaml",
    ),
)


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test: ast.expr = node.test
    if not isinstance(test, ast.Compare):
        return False
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    if len(test.comparators) != 1:
        return False
    comparator: ast.expr = test.comparators[0]
    if not isinstance(comparator, ast.Constant) or comparator.value != "__main__":
        return False
    left: ast.expr = test.left
    return isinstance(left, ast.Name) and left.id == "__name__"


def _has_main_guard(source: str) -> bool:
    try:
        tree: ast.Module = ast.parse(source)
    except SyntaxError:
        return False
    return any(_is_main_guard(node) for node in tree.body)


def _extract_module_names(run_text: str) -> list[str]:
    joined: str = re.sub(r"\\\r?\n", "", run_text)
    lines: list[str] = [
        line for line in joined.splitlines() if not line.lstrip().startswith("#")
    ]
    cleaned: str = "\n".join(lines)
    return re.findall(r"python -m ([\w.]+)", cleaned)


def test_infra_steps_run() -> None:
    failures: list[str] = []
    judged: int = 0
    for workflow_name, job_id, step_name in _WORKFLOW_STEPS:
        workflow_path: Path = ROOT / ".github" / "workflows" / workflow_name
        try:
            document: object = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            failures.append(
                f"{workflow_name}: could not load workflow for job {job_id!r} "
                f"step {step_name!r}: {exc}"
            )
            continue
        if not isinstance(document, dict):
            failures.append(
                f"{workflow_name}: workflow document for job {job_id!r} "
                f"step {step_name!r} is not a mapping"
            )
            continue
        jobs: object = document.get("jobs")
        if not isinstance(jobs, dict) or job_id not in jobs:
            failures.append(
                f"{workflow_name}: job {job_id!r} for step {step_name!r} was not found"
            )
            continue
        job: object = jobs[job_id]
        if not isinstance(job, dict):
            failures.append(
                f"{workflow_name}: job {job_id!r} for step {step_name!r} "
                "is not a mapping"
            )
            continue
        steps: object = job.get("steps")
        if not isinstance(steps, list):
            failures.append(
                f"{workflow_name}: job {job_id!r} for step {step_name!r} "
                "has no steps list"
            )
            continue
        matching: list[dict[str, object]] = [
            step
            for step in steps
            if isinstance(step, dict) and step.get("name") == step_name
        ]
        if len(matching) != 1:
            failures.append(
                f"{workflow_name}: expected exactly one step named "
                f"{step_name!r} in job {job_id!r}, found {len(matching)}"
            )
            continue
        run_value: object = matching[0].get("run")
        if not isinstance(run_value, str) or not run_value.strip():
            failures.append(
                f"{workflow_name}: step {step_name!r} in job {job_id!r} has no run text"
            )
            continue
        run_text: str = run_value
        modules: list[str] = _extract_module_names(run_text)
        if len(modules) != 1:
            failures.append(
                f"{workflow_name}: step {step_name!r} in job {job_id!r} "
                f"must invoke exactly one python -m module, found "
                f"{len(modules)}: {modules}"
            )
            continue
        module_name: str = modules[0]
        try:
            spec: ModuleSpec | None = importlib.util.find_spec(module_name)
        except ModuleNotFoundError as exc:
            failures.append(
                f"{workflow_name}: module {module_name!r} for step "
                f"{step_name!r} in job {job_id!r} could not be resolved: {exc}"
            )
            continue
        if spec is None:
            failures.append(
                f"{workflow_name}: module {module_name!r} for step "
                f"{step_name!r} in job {job_id!r} could not be resolved"
            )
            continue
        origin: str | None = spec.origin
        if not origin:
            failures.append(
                f"{workflow_name}: module {module_name!r} for step "
                f"{step_name!r} in job {job_id!r} has no origin"
            )
            continue
        try:
            source: str = Path(origin).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            failures.append(
                f"{workflow_name}: module {module_name!r} for step "
                f"{step_name!r} in job {job_id!r} could not be read from "
                f"{origin}: {exc}"
            )
            continue
        judged += 1
        if not _has_main_guard(source):
            failures.append(
                f"{workflow_name}: module {module_name!r} for step "
                f"{step_name!r} in job {job_id!r} has no top-level "
                f'if __name__ == "__main__": statement'
            )
            continue
    assert failures == [], "\n".join(failures)
    assert judged == 3, f"expected to judge exactly 3 steps, judged {judged}"


@pytest.mark.live_contact("tests/ci/fixtures/ci_checks_run_omn28352.json")
def test_each_step_names_a_module_recorded_refusing_and_passing(
    recorded_response: dict[str, object],
) -> None:
    response = recorded_response["response"]
    assert isinstance(response, dict)
    for workflow_name, job_id, step_name in _WORKFLOW_STEPS:
        document = yaml.safe_load(
            (ROOT / ".github" / "workflows" / workflow_name).read_text(encoding="utf-8")
        )
        (step,) = [
            s for s in document["jobs"][job_id]["steps"] if s.get("name") == step_name
        ]
        (module_name,) = _extract_module_names(step["run"])
        recorded = response[module_name]
        assert recorded["planted"]["exit_code"] != 0, module_name
        assert recorded["planted"]["result_lines"], module_name
        assert recorded["clean"]["exit_code"] == 0, module_name
        assert recorded["clean"]["result_lines"], module_name

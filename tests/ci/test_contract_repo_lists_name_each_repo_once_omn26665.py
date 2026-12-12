# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Contract repository lists must name each repository once (OMN-26665).

Falsifier: a list containing two names for the same repository makes the
evidence sweep unable to choose a single contract file.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]

ALIASES: dict[str, str] = {"omnidash-v2": "omnidash"}

WORKFLOW_PATHS: tuple[Path, ...] = (
    ROOT / ".github/workflows/evidence-autoclose-sweep.yml",
    ROOT / ".github/workflows/in-progress-probe-hygiene.yml",
)
PULL_ALL_PATH: Path = ROOT / "scripts/pull-all.sh"


def _canonical(name: str) -> str:
    return ALIASES.get(name, name)


def find_clashes(names: Sequence[str]) -> list[tuple[str, str]]:
    """Return every pair of names in ``names`` resolving to one repository."""
    clashes: list[tuple[str, str]] = []
    materialized = list(names)
    for index, left in enumerate(materialized):
        for right in materialized[index + 1 :]:
            if _canonical(left) == _canonical(right):
                clashes.append((left, right))
    return clashes


def _workflow_lists(path: Path) -> list[tuple[str, list[str]]]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    lists: list[tuple[str, list[str]]] = []
    if not isinstance(document, dict):
        return lists

    jobs = document.get("jobs")
    if not isinstance(jobs, dict):
        return lists

    for job_name, job in jobs.items():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue

        for step_index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            env = step.get("env")
            if not isinstance(env, dict):
                continue
            value = env.get("CONTRACT_REPOS")
            if not isinstance(value, str):
                continue

            step_name = step.get("name")
            if not isinstance(step_name, str) or not step_name:
                step_name = step.get("id")
            if not isinstance(step_name, str) or not step_name:
                step_name = f"step {step_index}"

            source = f"{path.relative_to(ROOT)} :: {job_name} :: {step_name}"
            lists.append((source, value.split()))

    return lists


def _pull_all_list(path: Path) -> tuple[str, list[str]]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^REPOS=\(\n(.*?)\n\)", text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise ValueError(f"REPOS array not found in {path}")

    names: list[str] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if line:
            names.append(line)

    source = f"{path.relative_to(ROOT)} :: REPOS"
    return source, names


def _collect_lists() -> list[tuple[str, list[str]]]:
    collected: list[tuple[str, list[str]]] = []
    for path in WORKFLOW_PATHS:
        collected.extend(_workflow_lists(path))
    collected.append(_pull_all_list(PULL_ALL_PATH))
    return collected


CONTRACT_REPO_LISTS = _collect_lists()


def test_find_clashes_positive_control() -> None:
    assert find_clashes(["omnidash", "omnidash-v2"]) == [("omnidash", "omnidash-v2")]
    assert find_clashes(["omnimarket", "omnimarket"]) == [("omnimarket", "omnimarket")]
    assert find_clashes(["omnidash", "omnimarket"]) == []


def test_workflows_yield_contract_repo_lists() -> None:
    for path in WORKFLOW_PATHS:
        assert _workflow_lists(path), (
            f"{path.relative_to(ROOT)} yielded no CONTRACT_REPOS lists"
        )

    for source, names in CONTRACT_REPO_LISTS:
        assert "omnidash" in names, f"{source} does not contain omnidash"


@pytest.mark.parametrize(
    ("source", "names"),
    CONTRACT_REPO_LISTS,
    ids=[source for source, _ in CONTRACT_REPO_LISTS],
)
def test_contract_repo_list_names_each_repo_once(source: str, names: list[str]) -> None:
    clashes = find_clashes(names)
    assert not clashes, f"{source}: {clashes[0][0]} and {clashes[0][1]}"

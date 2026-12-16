# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-27694 -- a pull_request workflow cancels the runs its newer push supersedes.

Every workflow triggered by ``pull_request`` carries a top-level concurrency
group keyed on the pull request, and ``cancel-in-progress`` is true for the
``pull_request`` event only: a push to main or dev and a merge_group entry
never cancel a run. A workflow whose ``pull_request`` types never include a
new head (``closed`` only) or that carries a ``cancel-in-progress-exempt``
comment with its reason publishes a durable side effect and is not cancelled.

Static workflow assertions only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
FIXTURES = ROOT / "tests" / "fixtures" / "omn27694"

NEVER_CANCELLED_EVENTS = ("push", "merge_group", "schedule", "workflow_dispatch")
PR_EXPRESSION = "${{ github.event_name == 'pull_request' }}"
EXEMPT = re.compile(r"^\s*#\s*cancel-in-progress-exempt:\s*\S", re.MULTILINE)


def _events(doc: dict[Any, Any]) -> dict[str, Any]:
    triggers = doc.get(True, doc.get("on"))
    if isinstance(triggers, dict):
        return {str(k): v for k, v in triggers.items()}
    if isinstance(triggers, list):
        return {str(k): None for k in triggers}
    return {str(triggers): None}


def _cancels(value: Any, event: str) -> bool | None:
    """Whether ``cancel-in-progress`` is true for ``event``; None if unreadable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.strip() == PR_EXPRESSION:
            return event == "pull_request"
        return None
    return None


def lint_workflow(name: str, text: str) -> list[str]:
    """Return the violations of the pull-request cancel rule in one workflow."""
    doc = yaml.safe_load(text)
    assert isinstance(doc, dict), name
    events = _events(doc)
    if "pull_request" not in events:
        return []
    problems: list[str] = []
    concurrency = doc.get("concurrency")
    if not isinstance(concurrency, dict) or "group" not in concurrency:
        return [f"{name}: pull_request workflow has no top-level concurrency group"]
    group = str(concurrency["group"])
    if "github.event.pull_request.number" not in group and "github.ref" not in group:
        problems.append(f"{name}: group {group!r} is not keyed on the pull request")
    if "cancel-in-progress" not in concurrency:
        return [*problems, f"{name}: concurrency block sets no cancel-in-progress"]
    value = concurrency["cancel-in-progress"]
    for event in NEVER_CANCELLED_EVENTS:
        if event in events and _cancels(value, event) is not False:
            problems.append(
                f"{name}: cancel-in-progress {value!r} can cancel a {event} run"
            )
    if _cancels(value, "pull_request") is None:
        problems.append(f"{name}: cancel-in-progress {value!r} is not recognised")
    elif _cancels(value, "pull_request") is False:
        pr_types = (events["pull_request"] or {}).get("types") or []
        closed_only = list(pr_types) == ["closed"]
        if not closed_only and not EXEMPT.search(text):
            problems.append(f"{name}: a newer push does not cancel a superseded run")
    return problems


def _workflow_files() -> list[Path]:
    return sorted(WORKFLOWS.glob("*.yml"))


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_pr_workflows_cancel_superseded(path: Path) -> None:
    problems = lint_workflow(path.name, path.read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems)


def test_pr_workflows_cancel_superseded_flags_constant_true_on_merge_group() -> None:
    text = (
        "on:\n  pull_request:\n  merge_group:\n"
        "concurrency:\n  group: ${{ github.event.pull_request.number || github.ref }}\n"
        "  cancel-in-progress: true\njobs: {}\n"
    )
    assert any("merge_group" in p for p in lint_workflow("x.yml", text))


def test_pr_workflows_cancel_superseded_accepts_event_expression() -> None:
    text = (
        "on:\n  pull_request:\n  push:\n  merge_group:\n"
        "concurrency:\n  group: ${{ github.event.pull_request.number || github.ref }}\n"
        f'  cancel-in-progress: "{PR_EXPRESSION}"\njobs: {{}}\n'
    )
    assert lint_workflow("x.yml", text) == []


def test_pr_workflows_cancel_superseded_flags_missing_group() -> None:
    text = "on:\n  pull_request:\njobs: {}\n"
    assert any("no top-level concurrency" in p for p in lint_workflow("x.yml", text))


def test_pr_workflows_cancel_recorded_file() -> None:
    """The recorded text of a no-cancel workflow is refused; its live file is the fix.

    The fixture is seed-provenance-check.yml as it stood at fc1fda0fa with its
    cancel-in-progress line removed. The live file of the same name runs on push
    and merge_group too, so it fails this test until its cancel-in-progress is
    set by event name.
    """
    recorded = FIXTURES / "seed-provenance-check.fc1fda0fa.no-cancel.yml.captured"
    problems = lint_workflow(
        "seed-provenance-check.yml", recorded.read_text(encoding="utf-8")
    )
    assert problems == [
        "seed-provenance-check.yml: concurrency block sets no cancel-in-progress"
    ]
    live = WORKFLOWS / "seed-provenance-check.yml"
    assert lint_workflow(live.name, live.read_text(encoding="utf-8")) == []

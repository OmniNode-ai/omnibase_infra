# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A draft pull request runs one quick failing check and nothing else (OMN-26815).

Ruling 2026-12-23T22:47:09Z: "You need to make sure that is the policy on all
repositories." This one file is the rule and its ratchet. A new workflow or job
that would run on a draft fails here. To copy it into a repository:

1. Copy this file and set ``REQUIRED_CHECK_NAMES`` to that repository's required
   contexts.
2. Make the required summary job run on a draft and give it this first step::

       - name: Refuse a draft
         id: draft-refusal
         if: github.event.pull_request.draft
         run: |
           echo "::error::This pull request is a draft. Mark it ready for review to run the tests."
           exit 1

3. Fix each finding of ``check``:

* a workflow that starts on ``pull_request`` or ``pull_request_target`` lists the
  types ``ready_for_review`` (marking ready runs it once on that head) and
  ``converted_to_draft`` (its concurrency group then cancels what is waiting);
* a ``push`` trigger names its branches or tags, or it runs on every push of
  a draft's branch;
* each of its jobs is skipped on a draft, by
  ``if: ${{ !github.event.pull_request.draft }}`` (joined to any condition it
  already has) or because it needs a job that is. A skipped job takes no runner.
  A ``push``, ``merge_group`` or scheduled run has no pull request, so the
  condition is true there;
* GitHub counts a skipped required check as passed, so a job that carries a
  required name takes another name on a draft (``draft_name``). The one context
  branch protection requires here is ``CI Summary``, which is never skipped;
* a manifest row whose job the draft condition can skip records
  ``skip_semantics: neutral_ok`` with this ticket. That waiver covers the draft
  skip only, and ``test_the_draft_waiver_covers_no_other_skip`` holds it there.

``CI Summary`` judges check runs on the head, so after ``ready_for_review`` the
skips the draft left there are no verdict (``draft_ready_check_runs``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from scripts.ci.ci_summary_gate import draft_ready_check_runs

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
DRAFT_CONDITION = "!github.event.pull_request.draft"
# The whole `if:` of a job whose only reason to skip is a draft.
DRAFT_IF = f"${{{{ {DRAFT_CONDITION} }}}}"
REFUSAL_STEP_ID = "draft-refusal"
REFUSAL_STEP_IF = "github.event.pull_request.draft"
PULL_REQUEST_EVENTS = ("pull_request", "pull_request_target")
DEFAULT_TYPES = ("opened", "synchronize", "reopened")
NEEDED_TYPES = ("ready_for_review", "converted_to_draft")
# The contexts branch protection requires on dev (read 2026-12-24T03:02Z).
REQUIRED_CHECK_NAMES = frozenset({"CI Summary"})

_DRAFT_NAME = re.compile(
    r"^\$\{\{ github\.event\.pull_request\.draft && '[^']*' \|\| '([^']*)' \}\}$"
)
# The status functions that let a job run although a job it needs was skipped.
_RUNS_PAST_A_SKIP = re.compile(r"\b(always|cancelled|failure)\(\)")


def draft_name(name: str) -> str:
    return (
        f"${{{{ github.event.pull_request.draft && '{name} (draft, not run)' "
        f"|| '{name}' }}}}"
    )


def ready_name(name: str) -> str:
    """The check name a job reports when the pull request is not a draft."""
    match = _DRAFT_NAME.match(name)
    return match.group(1) if match else name


def _pairs(node: yaml.Node | None) -> dict[str, tuple[yaml.Node, yaml.Node]]:
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {key.value: (key, value) for key, value in node.value}


def _text_of(pairs: dict[str, tuple[yaml.Node, yaml.Node]], key: str) -> str:
    found = pairs.get(key)
    if found and isinstance(found[1], yaml.ScalarNode):
        return str(found[1].value)
    return ""


def _expression(condition: str) -> str:
    condition = " ".join(condition.split())
    if condition.startswith("${{") and condition.endswith("}}"):
        condition = condition[3:-2].strip()
    return condition


def _conjuncts(expression: str) -> list[str]:
    """The top-level ``&&`` terms; empty when a top-level ``||`` joins them."""
    parts, depth, quoted, start = [], 0, False, 0
    for index, char in enumerate(expression):
        if char == "'":
            quoted = not quoted
        if quoted:
            continue
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0 and expression[index : index + 2] == "||":
            return []
        if depth == 0 and expression[index : index + 2] == "&&":
            parts.append(expression[start:index].strip())
            start = index + 2
    parts.append(expression[start:].strip())
    return parts


@dataclass
class Job:
    job_id: str
    key: yaml.Node
    body: yaml.MappingNode
    fields: dict[str, tuple[yaml.Node, yaml.Node]]
    condition: str
    needs: tuple[str, ...]
    refuses: bool

    @property
    def name(self) -> str:
        return ready_name(_text_of(self.fields, "name")) or self.job_id


def _jobs(document: yaml.Node | None) -> dict[str, Job]:
    jobs: dict[str, Job] = {}
    for job_id, (key, body) in _pairs(
        _pairs(document).get("jobs", (None, None))[1]
    ).items():
        fields = _pairs(body)
        needs_node = fields.get("needs", (None, None))[1]
        if isinstance(needs_node, yaml.SequenceNode):
            needs = tuple(item.value for item in needs_node.value)
        else:
            needs = (needs_node.value,) if needs_node is not None else ()
        steps_node = fields.get("steps", (None, None))[1]
        steps = steps_node.value if isinstance(steps_node, yaml.SequenceNode) else []
        refuses = bool(steps) and (
            _text_of(_pairs(steps[0]), "id") == REFUSAL_STEP_ID
            and _expression(_text_of(_pairs(steps[0]), "if")) == REFUSAL_STEP_IF
        )
        condition = _expression(_text_of(fields, "if"))
        jobs[job_id] = Job(job_id, key, body, fields, condition, needs, refuses)
    return jobs


def _skipped_on_a_draft(job_id: str, jobs: dict[str, Job]) -> bool:
    job = jobs.get(job_id)
    if job is None or job.refuses:
        return False
    if DRAFT_CONDITION in _conjuncts(job.condition):
        return True
    return not _RUNS_PAST_A_SKIP.search(job.condition) and any(
        _skipped_on_a_draft(needed, jobs) for needed in job.needs
    )


def _pull_request_triggers(
    document: yaml.Node | None,
) -> list[tuple[str, yaml.Node, yaml.Node | None, list[str]]]:
    """``(event, key, value, types)`` for each pull request trigger to hold."""
    on = _pairs(document).get("on", (None, None))[1]
    if on is None:
        return []
    if not isinstance(on, yaml.MappingNode):
        names = on.value if isinstance(on, yaml.SequenceNode) else [on]
        return [
            (item.value, item, None, list(DEFAULT_TYPES))
            for item in names
            if item.value in PULL_REQUEST_EVENTS
        ]
    triggers = []
    for event, (key, value) in _pairs(on).items():
        if event not in PULL_REQUEST_EVENTS:
            continue
        declared = _pairs(value).get("types", (None, None))[1]
        if isinstance(declared, yaml.SequenceNode):
            types = [item.value for item in declared.value]
        elif declared is not None:
            types = [declared.value]
        else:
            types = list(DEFAULT_TYPES)
        # A closed pull request run is the merge's own, never a draft's.
        if types != ["closed"]:
            triggers.append((event, key, value, types))
    return triggers


def _workflows(root: Path) -> list[Path]:
    return sorted((root / ".github" / "workflows").glob("*.y*ml"))


def _compose(path: Path) -> yaml.Node | None:
    return yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)


def _push_on_every_branch(document: yaml.Node | None) -> bool:
    """A push trigger with no branch or tag filter runs on a draft's own pushes."""
    on = _pairs(document).get("on", (None, None))[1]
    if on is None:
        return False
    if not isinstance(on, yaml.MappingNode):
        names = on.value if isinstance(on, yaml.SequenceNode) else [on]
        return any(item.value == "push" for item in names)
    push = _pairs(on).get("push")
    return push is not None and not {"branches", "tags"} & set(_pairs(push[1]))


def check(root: Path, required: frozenset[str] = REQUIRED_CHECK_NAMES) -> list[str]:
    findings: list[str] = []
    refusing = 0
    for path in _workflows(root):
        document = _compose(path)
        jobs = _jobs(document)
        refusing += sum(job.refuses for job in jobs.values())
        if _push_on_every_branch(document):
            findings.append(f"{path.name}: push names no branch, so a draft runs it")
        triggers = _pull_request_triggers(document)
        if not triggers:
            continue
        for event, _, _, types in triggers:
            findings += [
                f"{path.name}: {event} types lack {needed}"
                for needed in NEEDED_TYPES
                if needed not in types
            ]
        for job_id, job in jobs.items():
            where = f"{path.name}: job {job_id}"
            if job.refuses:
                if job.needs and "always()" not in job.condition:
                    findings.append(f"{where} refuses drafts but can itself be skipped")
                continue
            if not _skipped_on_a_draft(job_id, jobs):
                findings.append(f"{where} runs on a draft")
            if job.name not in required or "uses" in job.fields:
                continue
            if _text_of(job.fields, "name") != draft_name(job.name):
                findings.append(
                    f"{where}: a skipped draft run would report the required name "
                    f"'{job.name}', which GitHub counts as passed"
                )
            others = [t for t in _conjuncts(job.condition) if t != DRAFT_CONDITION]
            if others not in ([], [""], ["always()"]) or (
                job.needs and "always()" not in others
            ):
                findings.append(
                    f"{where}: required job '{job.name}' can be skipped for a reason "
                    "other than a draft"
                )
    if refusing != 1:
        findings.append(
            f"exactly one job must hold the {REFUSAL_STEP_ID} step; found {refusing}"
        )
    return findings


# --- the ratchet -------------------------------------------------------------

GATE = """\
name: CI
on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review, converted_to_draft]
jobs:
  summary:
    name: CI Summary
    runs-on: fleet
    steps:
      - id: draft-refusal
        if: github.event.pull_request.draft
        run: exit 1
"""


def _repo(tmp_path: Path, **workflows: str) -> Path:
    directory = tmp_path / ".github" / "workflows"
    directory.mkdir(parents=True)
    for name, body in {"ci": GATE, **workflows}.items():
        (directory / f"{name}.yml").write_text(body, encoding="utf-8")
    return tmp_path


def _findings(root: Path) -> str:
    return "\n".join(check(root))


def test_this_repository_follows_the_rule() -> None:
    assert check(REPO_ROOT) == []


def test_a_draft_named_job_stays_readable_as_enforced() -> None:
    """The advisory-job gate reads a job's id and literal name, not an expression.

    A draft-named job whose id is not its context is therefore needed by the
    refusing summary job of its own file, which is how that gate sees it.
    """
    for path in _workflows(REPO_ROOT):
        jobs = _jobs(_compose(path))
        summaries = [job for job in jobs.values() if job.refuses]
        for job_id, job in jobs.items():
            name = _text_of(job.fields, "name")
            if name != ready_name(name) and job_id != ready_name(name):
                assert any(job_id in s.needs for s in summaries), path.name


def test_a_new_pull_request_workflow_without_the_rule_is_refused(
    tmp_path: Path,
) -> None:
    root = _repo(
        tmp_path,
        new="on:\n  pull_request: {}\njobs:\n  lint:\n    runs-on: fleet\n",
    )
    findings = _findings(root)
    assert "new.yml: pull_request types lack ready_for_review" in findings
    assert "new.yml: pull_request types lack converted_to_draft" in findings
    assert "new.yml: job lint runs on a draft" in findings


def test_a_push_trigger_that_names_no_branch_is_refused(tmp_path: Path) -> None:
    body = "on:\n  push:\njobs:\n  lint:\n    runs-on: fleet\n"
    root = _repo(tmp_path, new=body)
    assert check(root) == ["new.yml: push names no branch, so a draft runs it"]
    named = body.replace("  push:\n", "  push:\n    branches: [main]\n")
    (root / ".github/workflows/new.yml").write_text(named, encoding="utf-8")
    assert check(root) == []


def test_a_job_skipped_with_its_dependency_needs_no_line_of_its_own(
    tmp_path: Path,
) -> None:
    body = (
        "on:\n  pull_request:\n"
        "    types: [opened, ready_for_review, converted_to_draft]\n"
        "jobs:\n"
        f"  first:\n    if: ${{{{ {DRAFT_CONDITION} }}}}\n    runs-on: fleet\n"
        "  second:\n    needs: first\n    if: needs.first.outputs.x == 'y'\n"
        "    runs-on: fleet\n"
        "  third:\n    needs: first\n    if: always()\n    runs-on: fleet\n"
    )
    findings = check(_repo(tmp_path, new=body))
    assert findings == ["new.yml: job third runs on a draft"]


@pytest.mark.parametrize(
    "condition",
    [
        f"{DRAFT_CONDITION} || github.event_name == 'push'",
        f"always() && ({DRAFT_CONDITION} || true)",
    ],
)
def test_a_draft_condition_that_does_not_hold_the_job_is_refused(
    tmp_path: Path, condition: str
) -> None:
    body = (
        "on:\n  pull_request:\n"
        "    types: [opened, ready_for_review, converted_to_draft]\n"
        f"jobs:\n  lint:\n    if: >-\n      ${{{{ {condition} }}}}\n"
        "    runs-on: fleet\n"
    )
    assert check(_repo(tmp_path, new=body)) == ["new.yml: job lint runs on a draft"]


def test_a_required_check_never_reports_its_own_name_from_a_draft(
    tmp_path: Path,
) -> None:
    body = (
        "on:\n  pull_request:\n"
        "    types: [opened, ready_for_review, converted_to_draft]\n"
        f"jobs:\n  crlf-gate:\n    name: CRLF Gate\n"
        f"    if: ${{{{ {DRAFT_CONDITION} }}}}\n    runs-on: fleet\n"
    )
    root = _repo(tmp_path, new=body)
    required = frozenset({"CI Summary", "CRLF Gate"})
    assert any(
        "a skipped draft run would report the required name" in finding
        for finding in check(root, required)
    )
    named = body.replace("name: CRLF Gate", f"name: {draft_name('CRLF Gate')}")
    (root / ".github/workflows/new.yml").write_text(named, encoding="utf-8")
    assert check(root, required) == []


def test_the_ready_name_of_a_draft_named_job_is_the_plain_context() -> None:
    expression = (
        "${{ github.event.pull_request.draft && 'CRLF Gate (draft, not run)' "
        "|| 'CRLF Gate' }}"
    )
    assert ready_name(expression) == "CRLF Gate"
    assert ready_name("Plain") == "Plain"


def test_a_repository_without_a_refusing_job_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / ".github" / "workflows"
    directory.mkdir(parents=True)
    assert check(tmp_path) == [
        "exactly one job must hold the draft-refusal step; found 0"
    ]


def _waived_rows() -> list[dict[str, object]]:
    manifest = yaml.safe_load(
        (REPO_ROOT / ".github" / "required-checks.yaml").read_text(encoding="utf-8")
    )
    return [
        gate
        for gate in manifest["gates"]
        if gate.get("skip_semantics") == "neutral_ok"
        and "OMN-26815" in str(gate.get("rationale"))
    ]


def test_the_draft_waiver_covers_no_other_skip() -> None:
    rows = _waived_rows()
    assert rows
    for row in rows:
        workflow = str(row.get("workflow") or row.get("caller_workflow"))
        path = row.get("job_path")
        job_id = str(path[0] if isinstance(path, list) else row.get("caller_job"))
        jobs = _jobs(_compose(REPO_ROOT / ".github" / "workflows" / workflow))
        job = jobs[job_id]
        terms = _conjuncts(job.condition)
        assert DRAFT_CONDITION in terms, row["name"]
        others = [term for term in terms if term != DRAFT_CONDITION]
        assert others in ([], ["always()"]), row["name"]
        assert not job.needs or others == ["always()"], row["name"]


_DRAFT_RUN_ID, _READY_RUN_ID = 100, 200
_TIMELINE: list[dict[str, object]] = [
    {"event": "ready_for_review", "created_at": "2026-12-23T12:00:00Z"}
]
_RUNS: list[dict[str, object]] = [
    {
        "id": run_id,
        "workflow_id": 7,
        "event": "pull_request",
        "head_sha": "head",
        "status": "completed",
        "created_at": created,
    }
    for run_id, created in (
        (_DRAFT_RUN_ID, "2026-12-23T10:00:00Z"),
        (_READY_RUN_ID, "2026-12-23T12:00:02Z"),
    )
]


def _row(run_id: int, conclusion: str) -> dict[str, object]:
    return {
        "name": "dispatcher-route-coverage",
        "head_sha": "head",
        "status": "completed",
        "conclusion": conclusion,
        "details_url": f"https://github.com/o/r/actions/runs/{run_id}/job/{run_id}",
    }


def _judged(
    rows: list[dict[str, object]], timeline: list[dict[str, object]]
) -> list[dict[str, object]] | None:
    return draft_ready_check_runs(rows, _RUNS, timeline, "head", "CI Summary")[0]


def test_after_ready_a_skip_left_by_the_draft_is_no_verdict() -> None:
    draft_skip = _row(_DRAFT_RUN_ID, "skipped")
    ready_skip = _row(_READY_RUN_ID, "skipped")
    assert _judged([draft_skip], _TIMELINE) == []
    assert _judged([draft_skip, ready_skip], _TIMELINE) == [ready_skip]


def test_a_skip_stays_a_verdict_without_a_ready_transition() -> None:
    draft_skip = _row(_DRAFT_RUN_ID, "skipped")
    assert _judged([draft_skip], []) == [draft_skip]

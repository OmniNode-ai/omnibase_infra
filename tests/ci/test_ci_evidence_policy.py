# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""CI evidence-artifact honesty gate (OMN-18247, epic OMN-18232 phase 3).

THE DEFECT CLASS
    An evidence-producing job reports green while producing nothing. The plan
    names three independent ways that happens, and a gate closing one leaves the
    other two open:

    1. ``if-no-files-found: warn`` makes absence indistinguishable from a
       measured empty result;
    2. ``continue-on-error`` -- at STEP level or on the ENCLOSING JOB -- makes
       every failure inside irrelevant to the run's conclusion;
    3. an ``if: always()`` uploader runs after a failed producer and uploads
       whatever is on disk, including nothing.

    This module is the gate for form 1 (OMN-18247). Forms 2 and 3 are OMN-18249
    and OMN-18251 and extend this same module, because they read the same parsed
    structure and share the same declaration surface.

WHY PARSED STRUCTURE, NEVER FILE TEXT
    A comment mentioning ``if-no-files-found: error`` must not satisfy the gate,
    and a folded scalar or an unusual quoting style must not evade it. Every
    check below reads ``yaml.safe_load`` output.

THE RED CASE IS THE REAL JOB
    ``tests/fixtures/ci_evidence_policy/dev-lane-liveness.pre-repair.yml.captured``
    is a
    byte copy of ``.github/workflows/dev-lane-liveness.yml`` at
    ``01d23ff644895da86b9eafd4e824aa95286309a0`` -- the head this gate was
    written against, where both uploaders carry ``if-no-files-found: warn`` and
    no assertion step exists. The gate must reject it. A synthetic fixture would
    have let the plan's first draft ship: that draft read step-level suppression
    only, which the motivating job does not use.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
POLICY_PATH = REPO_ROOT / "config" / "ci_evidence_policy.yaml"
FIXTURES_DIR = (
    Path(__file__).resolve().parent.parent / "fixtures" / "ci_evidence_policy"
)

UPLOAD_ACTION = "actions/upload-artifact"
ASSERTION_SCRIPT = "assert_evidence_artifact.py"

# HALF THE MECHANISM, same shape as EXPECTED_LABELED_COMPOSE in
# tests/ci/test_compose_proof_teardown_policy.py and as the STRICT_GATE_JOBS
# registrations in scripts/ci/ci_summary_gate.py. Without this tuple, deleting an
# entry from config/ci_evidence_policy.yaml silently retires the gate for that
# artifact on a fully green run. With it, removing coverage costs a visible,
# reviewed edit to a test file.
EXPECTED_EVIDENCE_IDS: tuple[str, ...] = (
    # OMN-23177: the C11 delegation-legs record (dispatch only).
    "c11-delegation-legs",
    # OMN-19175: the C11 negative-paths record.
    "c11-negative-paths",
    # OMN-19195: the C12 provider-catalogue record.
    "c12-provider-catalogue",
    # OMN-23176: the C16 pinned-backend record (dispatch only).
    "c16-pinned-backends",
    # OMN-19181: the C16 receipt-identity record.
    "c16-receipt-identity",
    # OMN-19812: the C28 consumer-flow record.
    "c28-consumer-flow",
    # OMN-18276: ephemeral kind supplies candidate smoke evidence only.
    "candidate-boot-receipt",
    # OMN-19233: the staging delivery gate's verdict, read by the re-run selector.
    "lab-pass-gate-verdict",
    # OMN-18976: the lane observed on a merge that published no rebuild, the
    # source the re-emission job re-keys onto merges no run answered for.
    "lab-pass-observation-compose-dev",
    "lab-pass-receipt-compose-dev",
    # OMN-18572: the same lane, keyed by the OMNINODE_INFRA commit that changed
    # its onex-api image. A third claim about a third repository's commits; the
    # three artifact names cannot collide because each carries its own sha.
    "lab-pass-receipt-compose-dev-onex-api",
    "lab-pass-receipt-compose-dev-reemitted",
    # OMN-18268: the same lane, keyed by a SIBLING repository's merged sha.
    "lab-pass-receipt-compose-dev-sibling",
    "nonrequired-check-report",
    # OMN-19258: the zombie detector's receipt; its `scanned` map is the only
    # record that tells a clean detector run from a blind one.
    "pr-ci-zombie-detector-report",
    # OMN-16987: the provider-rung liveness canary's per-rung record.
    "provider-rung-canary",
    # OMN-19445: the daily R1/MD-14 front-door probe record.
    "r1-front-door-probe",
)


# --------------------------------------------------------------------------
# parsing helpers
# --------------------------------------------------------------------------
def _load_workflow(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssertionError(f"{path} did not parse to a mapping")
    return data


def _jobs(doc: dict[str, Any]) -> dict[str, Any]:
    jobs = doc.get("jobs") or {}
    return {k: v for k, v in jobs.items() if isinstance(v, dict)}


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in (job.get("steps") or []) if isinstance(s, dict)]


def _is_uploader(step: dict[str, Any]) -> bool:
    return UPLOAD_ACTION in str(step.get("uses") or "")


def _artifact_name(step: dict[str, Any]) -> str:
    return str((step.get("with") or {}).get("name") or "")


def _if_no_files_found(step: dict[str, Any]) -> str:
    """The effective setting. An omitted key is the action's default, ``warn``."""
    with_block = step.get("with") or {}
    if "if-no-files-found" not in with_block:
        return "warn (action default, key omitted)"
    return str(with_block["if-no-files-found"])


class AssertionInvocation(NamedTuple):
    artifact_id: str | None
    required_paths: tuple[str, ...]


def _logical_shell_lines(run: str) -> list[str]:
    lines: list[str] = []
    current = ""
    for raw_line in run.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        lines.append(current + line)
        current = ""
    if current:
        lines.append(current)
    return lines


def _assertion_invocations(step: dict[str, Any]) -> list[AssertionInvocation]:
    """Return concrete assertion-script invocations from a run step.

    The match is on shell tokens, not free text. Matched on script BASENAME
    because the delivery workflow checks this repository out into a subdirectory
    and invokes it as ``omnibase_infra/scripts/ci/assert_evidence_artifact.py``.
    """
    invocations: list[AssertionInvocation] = []
    run = str(step.get("run") or "")
    for line in _logical_shell_lines(run):
        try:
            words = shlex.split(line)
        except ValueError:
            continue
        if not words or words[0] in {"cat", "echo", "printf"}:
            continue
        script_index = next(
            (
                idx
                for idx, word in enumerate(words)
                if Path(word).name == ASSERTION_SCRIPT
            ),
            None,
        )
        if script_index is None:
            continue
        artifact_id: str | None = None
        required_paths: list[str] = []
        args = words[script_index + 1 :]
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg == "--artifact" and idx + 1 < len(args):
                artifact_id = args[idx + 1]
                idx += 2
                continue
            if arg.startswith("--artifact="):
                artifact_id = arg.split("=", 1)[1]
                idx += 1
                continue
            if arg == "--require" and idx + 1 < len(args):
                required_paths.append(args[idx + 1])
                idx += 2
                continue
            if arg.startswith("--require="):
                required_paths.append(arg.split("=", 1)[1])
                idx += 1
                continue
            idx += 1
        invocations.append(AssertionInvocation(artifact_id, tuple(required_paths)))
    return invocations


def _workflow_path(workflows_dir: Path, workflow: str) -> Path:
    rel = Path(workflow)
    prefix = Path(".github/workflows")
    if rel.parts[: len(prefix.parts)] == prefix.parts:
        rel = Path(*rel.parts[len(prefix.parts) :])
    return workflows_dir / rel


def _workflow_name(path: Path, workflows_dir: Path) -> str:
    try:
        return f".github/workflows/{path.relative_to(workflows_dir).as_posix()}"
    except ValueError:
        return path.name



# OMN-19998: the dev-lane-liveness workflow, with its two evidence chains, moved to the private
# operator repository because its lab jobs cannot be scheduled from a public one. These tests grade
# the gate against that workflow's captured text and its two captured policy entries.
MOVED_WORKFLOW = FIXTURES_DIR / "dev-lane-liveness.moved.yml.captured"
MOVED_ENTRIES = FIXTURES_DIR / "dev-lane-liveness.moved.entries.yaml.captured"


def moved_entry(artifact_id: str) -> dict[str, Any]:
    doc = yaml.safe_load(MOVED_ENTRIES.read_text(encoding="utf-8"))
    return next(e for e in doc["evidence_artifacts"] if str(e.get("id")) == artifact_id)


def moved_workflows_dir(tmp_path: Path) -> Path:
    staged = tmp_path / "moved-workflows"
    staged.mkdir()
    (staged / "dev-lane-liveness.yml").write_text(
        MOVED_WORKFLOW.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return staged


def load_policy(path: Path = POLICY_PATH) -> list[dict[str, Any]]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = doc.get("evidence_artifacts") or []
    if not entries:
        raise AssertionError(
            f"{path} declares no evidence artifacts. An empty policy is not a "
            "clean bill of health; it is a gate that checks nothing."
        )
    return list(entries)


def all_uploaders(root: Path = WORKFLOWS_DIR) -> list[tuple[str, str, dict[str, Any]]]:
    """Every upload-artifact step in every workflow, as (file, job id, step)."""
    found: list[tuple[str, str, dict[str, Any]]] = []
    for wf in sorted(root.rglob("*.y*ml")):
        doc = _load_workflow(wf)
        for job_id, job in _jobs(doc).items():
            for step in _steps(job):
                if _is_uploader(step):
                    found.append((_workflow_name(wf, root), job_id, step))
    return found


# --------------------------------------------------------------------------
# the rule the policy declares (reusable by the fixture tests below)
# --------------------------------------------------------------------------
def check_entry(entry: dict[str, Any], workflows_dir: Path) -> list[str]:
    """Return every violation this entry produces. Empty list means compliant."""
    problems: list[str] = []
    artifact_id = str(entry.get("id") or "")
    wf_rel = str(entry.get("workflow") or "")
    job_id = str(entry.get("job") or "")
    declared_name = str(entry.get("artifact_name") or "")
    required = list(entry.get("required_paths") or [])

    if not required:
        problems.append(f"{artifact_id}: declares no required_paths")

    wf_path = _workflow_path(workflows_dir, wf_rel)
    if not wf_path.is_file():
        problems.append(f"{artifact_id}: workflow {wf_rel} does not exist")
        return problems

    doc = _load_workflow(wf_path)
    job = _jobs(doc).get(job_id)
    if job is None:
        problems.append(f"{artifact_id}: job '{job_id}' not found in {wf_rel}")
        return problems

    steps = _steps(job)

    # --- OMN-18249: suppression, at EITHER level ---------------------------
    #
    # The motivating example used the JOB-level form, and the plan's first
    # draft read step level only -- so that draft would have passed the very
    # workflow it was written for. Both are read here, off parsed structure.
    if job.get("continue-on-error"):
        problems.append(
            f"{artifact_id}: job {wf_rel}:{job_id} carries continue-on-error. "
            f"Every step failure inside it becomes irrelevant to the run's "
            f"conclusion, including the assertion that protects this artifact. "
            f"This is the form the lab-load probe used while it was dead."
        )

    producer_step = str(entry.get("producer_step") or "")
    if not producer_step:
        problems.append(
            f"{artifact_id}: declares no producer_step, so the gate cannot tell "
            f"which step writes the evidence and cannot check it for suppression."
        )
    producer_indexes = [
        idx
        for idx, step in enumerate(steps)
        if str(step.get("name") or "") == producer_step
    ]
    if producer_step and not producer_indexes:
        problems.append(
            f"{artifact_id}: no step in {wf_rel}:{job_id} is named "
            f"{producer_step!r}. A producer declaration that resolves to nothing "
            f"is a gate that checks nothing."
        )

    uploader_indexes = [
        idx
        for idx, step in enumerate(steps)
        if _is_uploader(step) and _artifact_name(step) == declared_name
    ]

    if not uploader_indexes:
        problems.append(
            f"{artifact_id}: no upload-artifact step in {wf_rel}:{job_id} names "
            f"'{declared_name}'. A declaration that resolves to nothing is a gate "
            f"that checks nothing."
        )
        return problems

    if len(uploader_indexes) > 1:
        problems.append(
            f"{artifact_id}: {wf_rel}:{job_id} has {len(uploader_indexes)} "
            f"upload-artifact steps named '{declared_name}'. The evidence policy "
            "requires one declared uploader so the assertion cannot shadow a sibling."
        )

    uploader_index = uploader_indexes[0]
    uploader = steps[uploader_index]

    # AC1, first half: absence must be a failure, never a warning.
    setting = _if_no_files_found(uploader)
    if setting != "error":
        problems.append(
            f"{artifact_id}: uploader in {wf_rel}:{job_id} has "
            f"if-no-files-found: {setting}; declared evidence artifacts require "
            f"'error'."
        )

    # AC1, second half: the zero-byte case if-no-files-found cannot see.
    assertion_index: int | None = None
    assertion_requires: tuple[str, ...] | None = None
    for idx in range(uploader_index):
        matching = [
            invocation
            for invocation in _assertion_invocations(steps[idx])
            if invocation.artifact_id == artifact_id
        ]
        if matching:
            assertion_index = idx
            assertion_requires = matching[-1].required_paths
            break

    if assertion_index is None:
        problems.append(
            f"{artifact_id}: no step before the uploader in {wf_rel}:{job_id} runs "
            f"{ASSERTION_SCRIPT} --artifact {artifact_id}. if-no-files-found: error "
            f"fires only when NO path matches, so a zero-byte file satisfies it."
        )
        return problems

    assertion = steps[assertion_index]
    if tuple(required) != assertion_requires:
        problems.append(
            f"{artifact_id}: assertion --require paths {list(assertion_requires or ())} "
            f"do not match policy required_paths {required}."
        )

    # An assertion that does not run when the producer failed is decorative:
    # the always() uploader would still upload the empty file.
    condition = str(assertion.get("if") or "")
    if "always()" not in condition:
        problems.append(
            f"{artifact_id}: the assertion step in {wf_rel}:{job_id} is not guarded "
            f"by if: always() (found: {condition!r}). A failed producer would skip it "
            f"and the uploader would still run."
        )

    if assertion.get("continue-on-error"):
        problems.append(
            f"{artifact_id}: the assertion step in {wf_rel}:{job_id} carries "
            f"continue-on-error, so it cannot fail the job it is asserting on."
        )

    # OMN-18249, step level. THE CHAIN, NOT THE WHOLE JOB. Only the three steps
    # that carry the evidence are checked: the producer that writes it, the
    # assertion that proves it, and the uploader that publishes it. Other steps
    # in the job may legitimately be best-effort -- `saturation-record`
    # downloads this run's lab half, prior records, and the last route reason,
    # and an ABSENT lab half is alert condition 4, the state that monitor most
    # needs to record. A rule that forced those to fail the job would demand a
    # wrong change, and a gate that demands a wrong change gets removed.
    for label, index in (
        ("producer", producer_indexes[0] if producer_indexes else None),
        ("assertion", assertion_index),
        ("uploader", uploader_index),
    ):
        if index is None:
            continue
        if steps[index].get("continue-on-error"):
            problems.append(
                f"{artifact_id}: the {label} step in {wf_rel}:{job_id} "
                f"({steps[index].get('name') or steps[index].get('uses')!r}) carries "
                f"continue-on-error. A suppressed evidence step reports green while "
                f"producing nothing, which is the whole defect class."
            )

    return problems


def _write_workflow(workflows_dir: Path, name: str, text: str) -> None:
    path = workflows_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _policy_entry(
    *,
    workflow: str = ".github/workflows/evidence.yml",
    job: str = "probe",
    artifact_name: str = "probe-artifact",
    required_paths: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": "probe",
        "workflow": workflow,
        "job": job,
        "artifact_name": artifact_name,
        "required_paths": required_paths or ["probe.json"],
    }


def test_gate_requires_assertion_paths_to_match_policy(tmp_path: Path) -> None:
    workflows = tmp_path / "workflows"
    _write_workflow(
        workflows,
        "evidence.yml",
        """
jobs:
  probe:
    steps:
      - name: Assert
        if: always()
        run: |
          python3 scripts/ci/assert_evidence_artifact.py \\
            --artifact probe \\
            --require other.json
      - uses: actions/upload-artifact@v4
        with:
          name: probe-artifact
          path: probe.json
          if-no-files-found: error
""",
    )
    problems = check_entry(_policy_entry(), workflows)
    assert any("do not match policy required_paths" in p for p in problems)


def test_gate_does_not_accept_artifact_prefix_or_echoed_assertions(
    tmp_path: Path,
) -> None:
    workflows = tmp_path / "workflows"
    _write_workflow(
        workflows,
        "evidence.yml",
        """
jobs:
  probe:
    steps:
      - name: Echo a different assertion
        if: always()
        run: echo "python3 scripts/ci/assert_evidence_artifact.py --artifact probe-extra --require probe.json"
      - uses: actions/upload-artifact@v4
        with:
          name: probe-artifact
          path: probe.json
          if-no-files-found: error
""",
    )
    problems = check_entry(_policy_entry(), workflows)
    joined = "\n".join(problems)
    assert ASSERTION_SCRIPT in joined
    assert "probe-extra" not in joined


def test_gate_rejects_duplicate_declared_uploaders(tmp_path: Path) -> None:
    workflows = tmp_path / "workflows"
    _write_workflow(
        workflows,
        "evidence.yml",
        """
jobs:
  probe:
    steps:
      - name: Assert
        if: always()
        run: python3 scripts/ci/assert_evidence_artifact.py --artifact probe --require probe.json
      - uses: actions/upload-artifact@v4
        with:
          name: probe-artifact
          path: probe.json
          if-no-files-found: error
      - uses: actions/upload-artifact@v4
        with:
          name: probe-artifact
          path: probe.json
          if-no-files-found: error
""",
    )
    problems = check_entry(_policy_entry(), workflows)
    assert any("upload-artifact steps named 'probe-artifact'" in p for p in problems)


def test_membership_binds_workflow_job_and_artifact_name(tmp_path: Path) -> None:
    workflows = tmp_path / "workflows"
    _write_workflow(
        workflows,
        "nested/other.yml",
        """
jobs:
  other:
    steps:
      - uses: actions/upload-artifact@v4
        with:
          name: probe-artifact
          path: probe.json
          if-no-files-found: error
""",
    )
    declared_uploaders = {
        (str(e.get("workflow")), str(e.get("job")), str(e.get("artifact_name")))
        for e in [_policy_entry()]
    }
    undeclared = [
        (wf_name, job_id, _artifact_name(step))
        for wf_name, job_id, step in all_uploaders(workflows)
        if (step.get("with") or {}).get("if-no-files-found") == "error"
        and (wf_name, job_id, _artifact_name(step)) not in declared_uploaders
    ]
    assert undeclared == [
        (".github/workflows/nested/other.yml", "other", "probe-artifact")
    ]


# --------------------------------------------------------------------------
# tests over the live tree
# --------------------------------------------------------------------------
def test_policy_declares_the_expected_ids() -> None:
    """Non-shrink guard: dropping an entry must cost a visible test edit."""
    declared = tuple(sorted(str(e.get("id")) for e in load_policy()))
    assert declared == EXPECTED_EVIDENCE_IDS, (
        "config/ci_evidence_policy.yaml's declared set drifted from the set pinned "
        "here. Adding coverage means adding the id to EXPECTED_EVIDENCE_IDS; "
        "REMOVING coverage is a decision, and this assertion is where it gets made."
    )


def test_declared_ids_are_unique() -> None:
    ids = [str(e.get("id")) for e in load_policy()]
    assert len(ids) == len(set(ids)), f"duplicate evidence artifact ids: {ids}"


@pytest.mark.parametrize("entry", load_policy(), ids=lambda e: str(e.get("id")))
def test_declared_evidence_artifact_is_asserted_at_its_uploader(
    entry: dict[str, Any],
) -> None:
    """AC1: an artifact that is zero bytes or absent fails its job at the uploader."""
    problems = check_entry(entry, WORKFLOWS_DIR)
    assert not problems, "\n".join(problems)


def test_every_fatal_absence_uploader_is_declared() -> None:
    """Structural membership: ``if-no-files-found: error`` IS the evidence claim.

    Its author is stating that absence is fatal. Such an uploader cannot opt out
    of the policy by being left out of the declaration file; the only way out is
    to downgrade the setting, which is a visible change to the workflow.
    """
    declared_uploaders = {
        (str(e.get("workflow")), str(e.get("job")), str(e.get("artifact_name")))
        for e in load_policy()
    }
    undeclared: list[str] = []
    for wf_name, job_id, step in all_uploaders():
        if (step.get("with") or {}).get("if-no-files-found") != "error":
            continue
        uploader_key = (wf_name, job_id, _artifact_name(step))
        if uploader_key not in declared_uploaders:
            undeclared.append(f"{wf_name}:{job_id} -> {_artifact_name(step)}")
    assert not undeclared, (
        "these uploaders set if-no-files-found: error (declaring absence fatal) but "
        "are absent from config/ci_evidence_policy.yaml:\n  " + "\n  ".join(undeclared)
    )


# --------------------------------------------------------------------------
# RED control: the real workflow at the head this gate was written against
# --------------------------------------------------------------------------
PRE_REPAIR_FIXTURE = FIXTURES_DIR / "dev-lane-liveness.pre-repair.yml.captured"


def test_fixture_is_present() -> None:
    """A missing fixture must fail loudly rather than silently skip the RED case."""
    assert PRE_REPAIR_FIXTURE.is_file(), (
        f"{PRE_REPAIR_FIXTURE} is missing. Without it nothing proves this gate is "
        "red on the tree it was written to reject, and a gate only ever seen green "
        "is indistinguishable from a gate that checks nothing."
    )


@pytest.mark.parametrize("artifact_id", ["lab-load", "saturation-record"])
def test_gate_is_red_on_the_pre_repair_lab_lane_workflow(
    artifact_id: str, tmp_path: Path
) -> None:
    """The plan's fixture: the real job at 01d23ff6, which the gate must reject."""
    staged = tmp_path / "workflows"
    staged.mkdir()
    (staged / "dev-lane-liveness.yml").write_text(
        PRE_REPAIR_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    entry = moved_entry(artifact_id)
    problems = check_entry(entry, staged)
    assert problems, (
        f"the gate passed {artifact_id} on the pre-repair lab-lane workflow. That "
        "tree carries if-no-files-found: warn and no assertion step, which is "
        "exactly the shape this gate exists to reject."
    )
    joined = "\n".join(problems)
    assert "if-no-files-found" in joined
    assert ASSERTION_SCRIPT in joined


# --------------------------------------------------------------------------
# the assertion script itself: red on absent and on zero bytes, green on bytes
# --------------------------------------------------------------------------
def _run_assertion(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ci" / ASSERTION_SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_assertion_fails_on_an_absent_file(tmp_path: Path) -> None:
    result = _run_assertion(
        ["--artifact", "probe", "--require", "missing.json"], tmp_path
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "ABSENT" in result.stdout


def test_assertion_fails_on_a_zero_byte_file(tmp_path: Path) -> None:
    """The lab-load probe's actual failure: the redirect creates the file, the
    producer dies, and the file is zero bytes. ``if-no-files-found: error``
    cannot see this, because the path matches."""
    (tmp_path / "lab-load.json").write_text("", encoding="utf-8")
    result = _run_assertion(
        ["--artifact", "lab-load", "--require", "lab-load.json"], tmp_path
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "EMPTY" in result.stdout


def test_assertion_fails_on_a_whitespace_only_file(tmp_path: Path) -> None:
    (tmp_path / "lab-load.json").write_text("\n  \t\n", encoding="utf-8")
    result = _run_assertion(
        ["--artifact", "lab-load", "--require", "lab-load.json"], tmp_path
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "BLANK" in result.stdout


def test_assertion_passes_on_a_measured_record(tmp_path: Path) -> None:
    """The green control. An assertion that is never seen to pass proves nothing."""
    (tmp_path / "lab-load.json").write_text(
        '{"busy": 3, "idle": 9}\n', encoding="utf-8"
    )
    result = _run_assertion(
        ["--artifact", "lab-load", "--require", "lab-load.json"], tmp_path
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "present and non-empty" in result.stdout


def test_assertion_refuses_an_invocation_with_nothing_to_assert(tmp_path: Path) -> None:
    result = _run_assertion(["--artifact", "probe"], tmp_path)
    assert result.returncode == 2, result.stdout + result.stderr


def test_assertion_fails_when_only_one_of_several_paths_is_empty(
    tmp_path: Path,
) -> None:
    """The directory-upload case: a sibling file makes the uploader happy while
    the file carrying the claim is empty."""
    (tmp_path / "record.json").write_text('{"ok": true}\n', encoding="utf-8")
    (tmp_path / "alerts.json").write_text("", encoding="utf-8")
    result = _run_assertion(
        [
            "--artifact",
            "saturation-record",
            "--require",
            "record.json",
            "--require",
            "alerts.json",
        ],
        tmp_path,
    )
    assert result.returncode == 1, result.stdout + result.stderr


# --------------------------------------------------------------------------
# OMN-18249: suppression at either level, RED on the real trees
# --------------------------------------------------------------------------
JOB_SUPPRESSED_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "fixtures"
    / "omn18253"
    / "dev-lane-liveness.pre-repair.yml.captured"
)


def test_the_job_level_suppression_fixture_is_present() -> None:
    assert JOB_SUPPRESSED_FIXTURE.is_file(), (
        f"{JOB_SUPPRESSED_FIXTURE} is missing. It is the SHARP red case for the "
        "suppression rule: a byte copy of the lab-lane workflow at b080d7eb, "
        "where OMN-18247 had already fixed the artifact settings, so job-level "
        "continue-on-error is the only remaining violation in it."
    )


def test_gate_is_red_on_job_level_suppression_in_the_real_workflow(
    tmp_path: Path,
) -> None:
    """AC1, job-level half, on the real job rather than a synthetic one.

    The plan's first draft read STEP-level suppression only, and this job's
    suppression is on the JOB, so that draft would have passed the very workflow
    it was written for. This fixture is what makes that impossible to repeat.
    """
    staged = tmp_path / "workflows"
    staged.mkdir()
    (staged / "dev-lane-liveness.yml").write_text(
        JOB_SUPPRESSED_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    entry = moved_entry("lab-load")
    problems = check_entry(entry, staged)
    assert problems, "the gate passed a workflow whose evidence job is suppressed"
    joined = "\n".join(problems)
    assert "carries continue-on-error" in joined
    assert "lab-load-probe" in joined


@pytest.mark.parametrize("suppressed", ["producer", "assertion", "uploader"])
def test_gate_is_red_on_step_level_suppression_anywhere_in_the_chain(
    suppressed: str, tmp_path: Path
) -> None:
    """AC1, step-level half, across all three steps that carry the evidence."""
    staged = tmp_path / "workflows"
    staged.mkdir()
    doc = yaml.safe_load(
        MOVED_WORKFLOW.read_text(encoding="utf-8")
    )
    steps = doc["jobs"]["lab-load-probe"]["steps"]
    index = {
        "producer": next(
            i
            for i, s in enumerate(steps)
            if str(s.get("name", "")).startswith("Probe the fleet")
        ),
        "assertion": next(
            i
            for i, s in enumerate(steps)
            if ASSERTION_SCRIPT in str(s.get("run") or "")
        ),
        "uploader": next(i for i, s in enumerate(steps) if _is_uploader(s)),
    }[suppressed]
    steps[index]["continue-on-error"] = True
    (staged / "dev-lane-liveness.yml").write_text(
        yaml.safe_dump(doc, sort_keys=False), encoding="utf-8"
    )

    entry = moved_entry("lab-load")
    problems = check_entry(entry, staged)
    assert problems, f"the gate passed a suppressed {suppressed} step"
    assert f"the {suppressed} step" in "\n".join(problems)


def test_gate_tolerates_suppression_on_a_best_effort_input_step(
    tmp_path: Path,
) -> None:
    """THE CONTROL. A gate that demands a wrong change gets removed.

    `saturation-record` suppresses three genuinely best-effort input steps.
    An ABSENT lab half is alert condition 4 -- the state the monitor most needs
    to record -- so forcing those to fail the job would make the monitor unable
    to report the very thing it watches for. Without this control, "reject every
    suppressed step in the job" reads as the stricter and therefore better rule.
    """
    job = _jobs(_load_workflow(MOVED_WORKFLOW))[
        "saturation-record"
    ]
    suppressed = [str(s.get("name")) for s in _steps(job) if s.get("continue-on-error")]
    assert suppressed, (
        "the best-effort input steps this control exists for are gone; if that "
        "was deliberate, delete this test with the reason, do not weaken it"
    )
    entry = moved_entry("saturation-record")
    assert not check_entry(entry, moved_workflows_dir(tmp_path)), (
        f"the gate rejected best-effort input steps {suppressed}, which are not "
        "part of the evidence chain"
    )


# --------------------------------------------------------------------------
# OMN-18251: an always-run uploader needs an assertion that CAN fail the job
# --------------------------------------------------------------------------
# WHY THIS IS A SEPARATE, INDEPENDENT PREDICATE AND NOT A FOURTH LINE IN
# check_entry().
#
# After OMN-18247 and OMN-18249 landed, this property already held: 18247
# requires a preceding assertion under `always()`, and 18249 requires neither it
# nor the enclosing job to be suppressed. Their conjunction IS this rule, and
# stating that plainly is more useful than inventing scope for this ticket.
#
# What is missing from an EMERGENT property is that nothing names it. Narrow
# either contributing rule later -- for a reason that looks entirely local to
# it -- and this one disappears with no test going red, which is the same
# silent-retirement shape the whole phase exists to close. So the predicate is
# computed HERE, from the parsed workflow, without calling check_entry, and the
# tests below drive it directly.
def assertion_can_fail_job(
    entry: dict[str, Any], workflows_dir: Path = WORKFLOWS_DIR
) -> tuple[bool, str]:
    """Can a failed assertion for this artifact actually fail its job?

    Returns ``(True, reason)`` only when every condition holds. Evaluated
    independently of :func:`check_entry` on purpose -- see the note above.
    """
    artifact_id = str(entry.get("id") or "")
    wf_rel = str(entry.get("workflow") or "")
    job_id = str(entry.get("job") or "")
    declared_name = str(entry.get("artifact_name") or "")

    wf_path = _workflow_path(workflows_dir, wf_rel)
    if not wf_path.is_file():
        return False, f"{artifact_id}: workflow {wf_rel} is absent"
    job = _jobs(_load_workflow(wf_path)).get(job_id)
    if job is None:
        return False, f"{artifact_id}: job {job_id} is absent"

    steps = _steps(job)
    uploader_at = next(
        (
            i
            for i, s in enumerate(steps)
            if _is_uploader(s) and _artifact_name(s) == declared_name
        ),
        None,
    )
    if uploader_at is None:
        return False, f"{artifact_id}: no uploader named {declared_name!r}"

    # The rule is conditioned on always(): an uploader that does NOT run after a
    # failed producer cannot upload the producer's absence in the first place.
    if "always()" not in str(steps[uploader_at].get("if") or ""):
        return True, f"{artifact_id}: uploader does not run under always(); rule N/A"

    assertion_at = next(
        (
            i
            for i in range(uploader_at)
            if any(
                inv.artifact_id == artifact_id
                for inv in _assertion_invocations(steps[i])
            )
        ),
        None,
    )
    if assertion_at is None:
        return False, (
            f"{artifact_id}: the always() uploader in {wf_rel}:{job_id} has no "
            f"preceding assertion, so it cannot tell a failed producer from a "
            f"producer that measured nothing"
        )
    assertion = steps[assertion_at]
    if "always()" not in str(assertion.get("if") or ""):
        return False, (
            f"{artifact_id}: the assertion is skipped when the producer fails, "
            f"which is the one case the always() uploader exists for"
        )
    if assertion.get("continue-on-error"):
        return False, f"{artifact_id}: the assertion step is suppressed"
    if job.get("continue-on-error"):
        return False, f"{artifact_id}: the enclosing job is suppressed"
    return True, f"{artifact_id}: assertion can fail the job"


@pytest.mark.parametrize("entry", load_policy(), ids=lambda e: str(e.get("id")))
def test_every_always_run_uploader_has_an_assertion_that_can_fail_the_job(
    entry: dict[str, Any],
) -> None:
    """AC1, on the live tree."""
    ok, reason = assertion_can_fail_job(entry)
    assert ok, reason


def _staged(tmp_path: Path, mutate: Any) -> Path:
    """Copy the live lab-lane workflow, apply ``mutate``, and stage it."""
    staged = tmp_path / "workflows"
    staged.mkdir()
    doc = yaml.safe_load(
        MOVED_WORKFLOW.read_text(encoding="utf-8")
    )
    mutate(doc["jobs"]["lab-load-probe"])
    (staged / "dev-lane-liveness.yml").write_text(
        yaml.safe_dump(doc, sort_keys=False), encoding="utf-8"
    )
    return staged


def _assertion_index(job: dict[str, Any]) -> int:
    return next(
        i
        for i, s in enumerate(job["steps"])
        if ASSERTION_SCRIPT in str(s.get("run") or "")
    )


def test_red_when_the_always_uploader_has_no_assertion(tmp_path: Path) -> None:
    """The plan's own wording: an uploader that cannot distinguish "the producer
    failed" from "the producer measured nothing" is the defect."""
    staged = _staged(tmp_path, lambda job: job["steps"].pop(_assertion_index(job)))
    entry = moved_entry("lab-load")
    ok, reason = assertion_can_fail_job(entry, staged)
    assert not ok and "no preceding assertion" in reason, reason


def test_red_when_the_assertion_is_skipped_on_a_failed_producer(
    tmp_path: Path,
) -> None:
    """`if: success()` on the assertion is the subtle form.

    The assertion looks present to a reader and to any check that only asks
    whether it exists, and it is skipped in exactly the case the always()
    uploader was added for.
    """

    def mutate(job: dict[str, Any]) -> None:
        job["steps"][_assertion_index(job)]["if"] = "success()"

    entry = moved_entry("lab-load")
    ok, reason = assertion_can_fail_job(entry, _staged(tmp_path, mutate))
    assert not ok and "skipped when the producer fails" in reason, reason


def test_red_when_the_assertion_is_suppressed(tmp_path: Path) -> None:
    def mutate(job: dict[str, Any]) -> None:
        job["steps"][_assertion_index(job)]["continue-on-error"] = True

    entry = moved_entry("lab-load")
    ok, reason = assertion_can_fail_job(entry, _staged(tmp_path, mutate))
    assert not ok and "assertion step is suppressed" in reason, reason


def test_red_when_the_enclosing_job_is_suppressed(tmp_path: Path) -> None:
    """The real pre-repair shape, reached through this predicate rather than
    through the suppression rule, which is the point of computing it here."""
    staged = tmp_path / "workflows"
    staged.mkdir()
    (staged / "dev-lane-liveness.yml").write_text(
        JOB_SUPPRESSED_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    entry = moved_entry("lab-load")
    ok, reason = assertion_can_fail_job(entry, staged)
    assert not ok, reason


def test_the_rule_does_not_apply_to_an_uploader_that_is_not_always_run(
    tmp_path: Path,
) -> None:
    """THE CONTROL, and it is synthetic for a stated reason.

    All five declared uploaders run under always() today, so there is no live
    example. Without this control the predicate could simply answer False for
    everything and every red case above would still pass. An uploader that does
    not run after a failed producer cannot upload the producer's absence, so the
    rule is genuinely not applicable to it -- and the predicate must say so
    rather than reject it.
    """

    def mutate(job: dict[str, Any]) -> None:
        job["steps"].pop(_assertion_index(job))
        for step in job["steps"]:
            if _is_uploader(step):
                step["if"] = "success()"

    entry = moved_entry("lab-load")
    ok, reason = assertion_can_fail_job(entry, _staged(tmp_path, mutate))
    assert ok and "rule N/A" in reason, reason


def test_the_diagnostics_bundle_is_deliberately_out_of_scope() -> None:
    """An honest limit, asserted so it cannot drift into an unnoticed hole.

    `candidate-boot-gate` uploads a SECOND artifact under always() with no
    assertion: pod logs, describes, events, the redacted render and the lane's
    parity ledger. It is a diagnostic bundle, not an evidence claim -- nothing
    reads it as proof that anything was exercised -- and its absence honestly
    means the failure produced none. It is therefore not declared, and this rule
    does not reach it. Recorded here because "the gate does not cover that" is
    only acceptable when somebody wrote down which "that".
    """
    job = _jobs(_load_workflow(WORKFLOWS_DIR / "deliver-dev-candidate-to-staging.yml"))[
        "candidate-boot-gate"
    ]
    always_uploaders = [
        _artifact_name(s)
        for s in _steps(job)
        if _is_uploader(s) and "always()" in str(s.get("if") or "")
    ]
    declared = {str(e.get("artifact_name")) for e in load_policy()}
    undeclared = [n for n in always_uploaders if n not in declared]
    assert undeclared == ["candidate-boot-gate-${{ github.run_id }}"], (
        "the set of undeclared always() uploaders in the boot-gate job changed: "
        f"{undeclared}. If a new one is an evidence claim, declare it; if it is "
        "another diagnostic bundle, widen this assertion and say why."
    )

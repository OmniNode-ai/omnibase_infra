# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Fail-closed verdict tests for the ``CI Summary`` poller (OMN-14127).

The ``CI Summary`` required context is posted by a NO-``needs`` poller that
calls ``scripts/ci/ci_summary_gate.py``. These tests pin the fail-closed,
default-deny verdict so the required gate can never silently rubber-stamp, and
they assert the infra-specific strict/skippable gate split faithfully mirrors
the old needs-based ci-summary pass/fail condition.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any, Self

import pytest
import yaml

from scripts.ci.ci_summary_gate import (
    ACTOR_CONDITIONAL_CONTEXTS,
    CANCELLED_SUPERSESSION_GRACE_S,
    DEV_BASE_ONLY_CONTEXTS,
    DOCS_ONLY_MARKER_JOB,
    DOCS_ONLY_SKIPPABLE_GATE_JOBS,
    EXIT_FAILURE,
    EXIT_PENDING,
    EXIT_SUCCESS,
    EXPECTED_EXTERNAL_CONTEXTS,
    EXTERNAL_GOOD_CONCLUSIONS,
    EXTERNAL_SWEEP_EXCLUSIONS,
    MEASURED_NOT_ENFORCED_CONTEXTS,
    NON_VERDICT_CONCLUSIONS,
    POST_FIXTURE_WINDOW_CONTEXTS,
    SKIPPABLE_GATE_JOBS,
    SOFT_ALLOWLIST,
    STRICT_GATE_JOBS,
    SWEEP_EXCLUSION_MAX_DAYS,
    SWEEP_GOOD_CONCLUSIONS,
    SWEEP_NON_PR_EVENTS,
    JobState,
    SweepExclusion,
    active_sweep_exclusions,
    applicable_external_contexts,
    cancellation_is_provisional,
    check_run_event_index,
    drop_superseded_non_verdicts,
    evaluate,
    evaluate_external_contexts,
    evaluate_external_sweep,
    latest_check_run_by_name,
    latest_check_run_rows,
    resolve_check_run_event,
    scoped_to_base,
    strict_gates_for_event,
    validate_sweep_exclusions,
)
from tests.ci.test_draft_runs_nothing_omn26815 import DRAFT_IF

pytestmark = pytest.mark.unit

# OMN-17199: the subset of EXPECTED_EXTERNAL_CONTEXTS that the merge-time
# check-run fixtures below can speak to at all. A context admitted after the
# last fixture window closed cannot appear in a payload captured before it
# existed, so replaying the historical windows against the FULL tuple would
# report a wedge that never happened and would tempt someone into fabricating
# rows for merged PRs that never ran the job. The runtime assertion is
# unaffected — see TestPostFixtureWindowContexts below, which proves each
# excluded context still blocks when absent from a live payload.
HISTORICAL_EXTERNAL_CONTEXTS: tuple[str, ...] = tuple(
    c for c in EXPECTED_EXTERNAL_CONTEXTS if c not in POST_FIXTURE_WINDOW_CONTEXTS
)


def _sweep_waiver(name: str) -> dict[str, SweepExclusion]:
    """A well-formed, unexpired synthetic sweep exclusion for ``name``.

    Used by the falsification controls below to isolate ONE layer at a time.
    Never a fixture for production behaviour: TestExternalSweepExclusions pins
    the shipped registry separately.
    """

    today = datetime.now(UTC).date()
    return {
        name: SweepExclusion(
            reason="synthetic, test-only: isolates layer 4 from layer 5",
            ticket="OMN-18960",
            added=today.isoformat(),
            expires=(today + timedelta(days=30)).isoformat(),
        )
    }


REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
DEPLOY_AGENT_GATE = "Deploy Agent Tests (OMN-15378) / deploy-agent-tests"
APPLICATION_DB_GATE = "Application Database Domain Enforcement (OMN-15361)"
CASCADE_REPORT_JOB = "CI cascade reason-graph (report-only)"

# Real, unedited `commits/{sha}/check-runs` rows captured from the 16 dev PRs
# merged 2026-07-29T23:04Z → 2026-07-30T14:54Z, filtered to merge-time state.
# See the file's `_provenance` block for the exact capture command.
EXTERNAL_FIXTURE = (
    REPO_ROOT
    / "tests"
    / "ci"
    / "fixtures"
    / "omn15496_merge_time_external_check_runs.json"
)


def _load_external_fixture() -> dict[str, Any]:
    loaded = json.loads(EXTERNAL_FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _external_fixture(pr: str) -> list[dict[str, object]]:
    """Merge-time external check-runs for one real merged dev PR."""
    entry = _load_external_fixture()["pull_requests"][pr]
    runs = entry["check_runs"]
    assert isinstance(runs, list) and runs
    return [dict(row) for row in runs]


def _load_workflow(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _inner_job_names(workflow: dict[str, Any]) -> set[str]:
    """Job ids and display names declared by a (called) workflow."""
    jobs: dict[str, Any] = workflow["jobs"]
    names = {str(job_id) for job_id in jobs}
    names |= {
        str((body or {}).get("name"))
        for body in jobs.values()
        if (body or {}).get("name")
    }
    return names


def _observable_job_names(workflow: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Names the Actions jobs API can report for ``workflow``'s own run.

    Returns ``(exact_names, remote_caller_prefixes)``. Verified against live run
    30506617326: a plain job reports its display name (falling back to its job
    id); a reusable-workflow caller that EXECUTES reports only
    ``"<caller display name> / <inner job name>"`` rows and never a row under
    its own job id (``merge-hold-gate / evaluate``, not ``merge-hold-gate``) — a
    bare caller row appears only when the caller itself skipped (``zone-filter``,
    ``Runtime Boot Smoke (compose)``). Inner jobs of a REMOTE reusable cannot be
    resolved from this repo, so those callers are returned as prefixes.
    """
    exact: set[str] = set()
    remote_prefixes: set[str] = set()
    for job_id, raw in workflow["jobs"].items():
        body: dict[str, Any] = raw or {}
        display = str(body.get("name") or job_id)
        uses = str(body.get("uses") or "")
        if not uses:
            exact.add(display)
            continue
        if uses.startswith("./"):
            called_path = REPO_ROOT / uses[2:]
            assert called_path.is_file(), (
                f"ci.yml job {job_id!r} calls {uses!r}, which does not exist"
            )
            exact |= {
                f"{display} / {inner}"
                for inner in _inner_job_names(_load_workflow(called_path))
            }
        else:
            remote_prefixes.add(display)
    return exact, remote_prefixes


def _job(
    name: str, conclusion: str | None, *, status: str = "completed", attempt: int = 1
) -> dict[str, object]:
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "run_attempt": attempt,
    }


def _all_gates(conclusion: str = "success") -> list[dict[str, object]]:
    """A full, passing snapshot: every strict + skippable gate present+good."""
    return [_job(g, conclusion) for g in (*STRICT_GATE_JOBS, *SKIPPABLE_GATE_JOBS)]


class TestRunningRowsHoldTheVerdictOmn20066:
    """In-run rows without a verdict must hold CI Summary at PENDING."""

    @pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending"])
    def test_running_unregistered_job_cannot_conclude_success(
        self, status: str
    ) -> None:
        """Every running status holds an otherwise passing snapshot."""
        jobs = _all_gates() + [_job("Some New Job", None, status=status)]
        code, report = evaluate(jobs, run_attempt=1)
        assert code == EXIT_PENDING, report
        assert (
            "  default-deny sweep rows still running (PENDING, re-polled): Some New Job"
            in report
        )

    @pytest.mark.parametrize("status", ["queued", "in_progress", "waiting", "pending"])
    def test_merge_group_running_unregistered_job_holds_pending(
        self, status: str
    ) -> None:
        """Merge-group gates also wait for unregistered in-run rows."""
        strict_gates = strict_gates_for_event("merge_group")
        jobs = [_job(g, "success") for g in (*strict_gates, *SKIPPABLE_GATE_JOBS)]
        jobs.append(_job("Some New Job", None, status=status))
        code, report = evaluate(jobs, run_attempt=1, strict_gates=strict_gates)
        assert code == EXIT_PENDING, report
        assert "Some New Job" in report

    def test_running_job_then_completed_success_concludes_success(self) -> None:
        """A successful completion clears the running row's pending verdict."""
        jobs = _all_gates() + [_job("Some New Job", None, status="in_progress")]
        jobs[-1] = _job("Some New Job", "success")
        code, report = evaluate(jobs, run_attempt=1)
        assert code == EXIT_SUCCESS, report
        assert "default-deny sweep rows still running" not in report

    def test_running_job_then_completed_failure_fails(self) -> None:
        """A failed completion remains a default-deny sweep failure."""
        jobs = _all_gates() + [_job("Some New Job", None, status="in_progress")]
        jobs[-1] = _job("Some New Job", "failure")
        code, report = evaluate(jobs, run_attempt=1)
        assert code == EXIT_FAILURE, report
        assert "default-deny sweep failures: Some New Job" in report
        assert "default-deny sweep rows still running" not in report

    def test_failure_wins_over_a_running_row(self) -> None:
        """A completed failure takes precedence over an undecided row."""
        jobs = _all_gates() + [
            _job("Failed New Job", "failure"),
            _job("Some New Job", None, status="in_progress"),
        ]
        code, report = evaluate(jobs, run_attempt=1)
        assert code == EXIT_FAILURE, report
        assert "default-deny sweep failures: Failed New Job" in report

    @pytest.mark.parametrize(
        "name", ["Test-Failure Ratchet Gate", "zone-filter / detect", "CI Summary"]
    )
    def test_allowlisted_running_rows_do_not_hold(self, name: str) -> None:
        """Advisory rows, reusable prefixes and the poller itself stay exempt."""
        jobs = _all_gates() + [_job(name, None, status="in_progress")]
        code, report = evaluate(jobs, run_attempt=1)
        assert code == EXIT_SUCCESS, report

    def test_only_ci_cascade_reason_graph_needs_ci_summary(self) -> None:
        """Every job waiting on CI Summary must be allowlisted.

        The poller now waits for every non-allowlisted row, so a job that waits
        on CI Summary without an allowlist entry would deadlock the poller
        until its deadline.
        """
        workflow = _load_workflow(CI_WORKFLOW)
        for job_id, job in workflow["jobs"].items():
            needs = job.get("needs", [])
            if isinstance(needs, str):
                needs = [needs]
            if "ci-summary" in needs:
                display_name = job.get("name") or job_id
                assert display_name in SOFT_ALLOWLIST, display_name


class TestDelegationSeamGateOmn20183:
    def test_seam_is_strict_and_success_passes(self) -> None:
        assert "delegation-seam-gate" in STRICT_GATE_JOBS
        assert "delegation-seam-gate" not in SOFT_ALLOWLIST
        code, report = evaluate(_all_gates("success"))
        assert code == EXIT_SUCCESS, report

    @pytest.mark.parametrize(
        "conclusion", ["failure", "skipped", "cancelled", "timed_out"]
    )
    def test_seam_non_success_fails(self, conclusion: str) -> None:
        jobs = [j for j in _all_gates() if j["name"] != "delegation-seam-gate"]
        code, report = evaluate(jobs + [_job("delegation-seam-gate", conclusion)])
        assert code == EXIT_FAILURE
        assert "delegation-seam-gate" in report

    def test_absent_seam_is_pending(self) -> None:
        jobs = [j for j in _all_gates() if j["name"] != "delegation-seam-gate"]
        code, report = evaluate(jobs)
        assert code == EXIT_PENDING
        assert "delegation-seam-gate" in report

    def test_seam_runs_unconditionally_in_main_ci(self) -> None:
        workflow = _load_workflow(CI_WORKFLOW)
        job = workflow["jobs"]["delegation-seam-gate"]
        assert job["name"] == "delegation-seam-gate"
        assert job["if"] == DRAFT_IF
        assert "needs" not in job
        assert job["runs-on"] == workflow["jobs"]["subscribe-wiring-health"]["runs-on"]
        assert job["env"] == {
            "ONEX_EVENT_BUS_TYPE": "inmemory",
            "LLM_ENDPOINT_CIDR_ALLOWLIST": "10.0.0.0/8",
        }
        assert all("if" not in step for step in job["steps"])
        assert any(
            "uv run pytest tests/integration/runtime/test_s8_delegation_fsm_seam.py"
            in step.get("run", "")
            for step in job["steps"]
        )
        assert not (CI_WORKFLOW.parent / "delegation-seam-gate.yml").exists()
        # Preserve the immediate poller; completeness is enforced by the strict tuple.
        assert "needs" not in workflow["jobs"]["ci-summary"]

    def test_stale_check_is_part_of_existing_validator_job(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["onex-validation"]
        steps = [
            step
            for step in job["steps"]
            if "scripts/validate.py unused_exemptions" in step.get("run", "")
        ]
        assert len(steps) == 1
        assert "if" not in steps[0]
        assert "continue-on-error" not in steps[0]
        assert job["name"] in STRICT_GATE_JOBS


class TestCiSummaryGate:
    def test_all_gates_success_is_success(self) -> None:
        code, _ = evaluate(_all_gates("success") + [_job("Detect Changes", "success")])
        assert code == EXIT_SUCCESS

    def test_skippable_gate_skipped_counts_as_pass(self) -> None:
        # A skippable gate (e.g. migration-integration on docs-only) may skip.
        jobs = [_job(g, "success") for g in STRICT_GATE_JOBS]
        jobs += [_job(g, "skipped") for g in SKIPPABLE_GATE_JOBS]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_strict_gate_skipped_is_failure(self) -> None:
        # A STRICT gate is unconditional in ci.yml; a skip must fail closed
        # (mirrors the old ``== "success"`` condition), never rubber-stamp.
        jobs = _all_gates("success")
        jobs[0] = _job(STRICT_GATE_JOBS[0], "skipped")
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert STRICT_GATE_JOBS[0] in report

    def test_strict_gate_failure_is_failure(self) -> None:
        jobs = _all_gates("success")
        jobs[1] = _job(STRICT_GATE_JOBS[1], "failure")
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert STRICT_GATE_JOBS[1] in report

    def test_lint_failure_alone_fails_ci_summary(self) -> None:
        """OMN-22545: the test matrix no longer waits for Lint, so CI Summary is
        the only thing that holds a merge when Lint is red.

        Every strict and skippable gate is green, the test matrix is green, and
        only Lint concludes ``failure``: the verdict must be FAILURE and the
        report must name Lint. With Lint green again the same snapshot passes,
        so the failure is Lint's and nothing else's.
        """
        # The snapshot below is the real outcome of a red Lint only if the test
        # matrix does not wait for it: a matrix still behind Lint would be
        # skipped, and a merge-base workflow shows exactly that.
        jobs = _load_workflow(CI_WORKFLOW)["jobs"]
        for name in ("detect-changes", "test-parallel"):
            needs = jobs[name].get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            assert "lint" not in needs, f"{name} still waits for lint: {needs!r}"
        green = _all_gates("success") + [_job("Detect Changes", "success")]
        code, _ = evaluate(green)
        assert code == EXIT_SUCCESS
        red = [_job("Lint", "failure") if j["name"] == "Lint" else j for j in green]
        assert any(j["name"] == "Lint" and j["conclusion"] == "failure" for j in red)
        code, report = evaluate(red)
        assert code == EXIT_FAILURE
        assert "Lint" in report

    def test_strict_gate_cancelled_is_failure(self) -> None:
        jobs = _all_gates("success")
        jobs[2] = _job(STRICT_GATE_JOBS[2], "cancelled")
        code, _ = evaluate(jobs)
        assert code == EXIT_FAILURE

    def test_skippable_gate_failure_is_failure(self) -> None:
        jobs = _all_gates("success")
        # Replace a skippable gate with a hard failure.
        target = SKIPPABLE_GATE_JOBS[0]
        jobs = [j for j in jobs if j["name"] != target] + [_job(target, "failure")]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert target in report

    def test_missing_gate_is_pending(self) -> None:
        # One aggregate gate absent entirely → not yet provable → PENDING.
        code, _ = evaluate(_all_gates("success")[:-1])
        assert code == EXIT_PENDING

    def test_gate_still_running_is_pending(self) -> None:
        jobs = _all_gates("success")
        jobs[0] = _job(STRICT_GATE_JOBS[0], None, status="in_progress")
        code, _ = evaluate(jobs)
        assert code == EXIT_PENDING

    def test_empty_run_is_pending_not_vacuous_success(self) -> None:
        # No jobs at all must never be a vacuous green.
        code, _ = evaluate([])
        assert code == EXIT_PENDING

    def test_leaf_failure_fails_even_before_gates_exist(self) -> None:
        # Default-deny sweep: a non-allowlisted leaf failure fails fast, even if
        # the aggregate gates have not been created yet. This is the class the
        # old ci-summary missed (detect-changes failure skips test-parallel →
        # tests-gate greens on ``skipped``).
        jobs = [_job("Detect Changes", "failure")]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert "Detect Changes" in report

    def test_test_split_failure_is_caught_by_sweep(self) -> None:
        # A single templated matrix leg failing must fail the gate.
        jobs = _all_gates("success") + [_job("Tests (Split 3/15)", "failure")]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert "Tests (Split 3/15)" in report

    def test_allowlisted_advisory_failure_is_ignored(self) -> None:
        # A failing advisory job (Test-Failure Ratchet Gate) must NOT block.
        jobs = _all_gates("success") + [_job("Test-Failure Ratchet Gate", "failure")]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_cascade_report_failure_does_not_change_the_verdict(self) -> None:
        jobs = _all_gates("success") + [_job(CASCADE_REPORT_JOB, "failure")]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_queued_cascade_report_does_not_hold_the_verdict_pending(self) -> None:
        jobs = _all_gates("success") + [_job(CASCADE_REPORT_JOB, None, status="queued")]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_allowlisted_runtime_boot_smoke_failure_is_ignored(self) -> None:
        # runtime-boot-smoke is advisory (OMN-9120); its reusable inner jobs
        # surface prefixed and must be covered by prefix-aware allowlisting.
        jobs = _all_gates("success") + [
            _job("Runtime Boot Smoke (compose) / boot", "failure")
        ]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_allowlisted_zone_filter_inner_failure_is_ignored(self) -> None:
        jobs = _all_gates("success") + [_job("zone-filter / detect-zone", "failure")]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_migration_conflict_failure_is_ignored(self) -> None:
        # Cross-Repo Migration Conflicts is not required and not in ci-summary.
        jobs = _all_gates("success") + [
            _job("Cross-Repo Migration Conflicts", "failure")
        ]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_self_job_is_excluded(self) -> None:
        # The poller's own in-progress/failed record must not affect the verdict.
        jobs = _all_gates("success") + [_job("CI Summary", None, status="in_progress")]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_partial_rerun_uses_latest_attempt(self) -> None:
        # Attempt 1 failed; attempt 2 re-ran the same gate and passed → SUCCESS.
        jobs = _all_gates("success")
        jobs[0] = _job(STRICT_GATE_JOBS[0], "failure", attempt=1)
        jobs.append(_job(STRICT_GATE_JOBS[0], "success", attempt=2))
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_run_attempt_filters_stale_failure_from_previous_attempt(self) -> None:
        jobs = [_job(j["name"], "failure", attempt=1) for j in _all_gates()]
        jobs.extend(_job(j["name"], "success", attempt=2) for j in _all_gates())
        code, _ = evaluate(jobs, run_attempt=2)
        assert code == EXIT_SUCCESS

    def test_current_attempt_missing_gate_is_pending_not_stale_failure(self) -> None:
        jobs = [_job(j["name"], "failure", attempt=1) for j in _all_gates()]
        current_attempt = _all_gates()[:-1]
        jobs.extend(_job(j["name"], "success", attempt=2) for j in current_attempt)
        code, report = evaluate(jobs, run_attempt=2)
        assert code == EXIT_PENDING
        assert _all_gates()[-1]["name"] in report

    def test_rerun_failed_carries_earlier_attempt_success_omn26703(self) -> None:
        # `gh run rerun --failed` writes attempt-2 rows only for the jobs it
        # re-ran (here the summary job and the docs-only marker); every gate that
        # passed in attempt 1 keeps its attempt-1 row. Filtering to attempt 2
        # alone read those gates as missing, and CI Summary polled to its
        # deadline on omnibase_infra#6351 (run 46027655660, attempt 2).
        jobs = _all_gates("success")
        jobs.append(_job("CI Summary", None, status="in_progress", attempt=2))
        code, report = evaluate(jobs, run_attempt=2)
        assert code == EXIT_SUCCESS, report

    def test_rerun_failed_still_pending_on_earlier_attempt_failure_omn26703(
        self,
    ) -> None:
        # Only a success carries. A gate that failed in attempt 1 and has no
        # attempt-2 row yet is not evidence of a pass: it stays PENDING.
        jobs = _all_gates("success")
        jobs[0] = _job(STRICT_GATE_JOBS[0], "failure", attempt=1)
        code, report = evaluate(jobs, run_attempt=2)
        assert code == EXIT_PENDING
        assert STRICT_GATE_JOBS[0] in report

    def test_rerun_failed_carried_success_is_replaced_by_current_failure_omn26703(
        self,
    ) -> None:
        jobs = _all_gates("success")
        jobs.append(_job(STRICT_GATE_JOBS[0], "failure", attempt=2))
        code, _ = evaluate(jobs, run_attempt=2)
        assert code == EXIT_FAILURE

    def test_same_attempt_duplicate_job_names_keep_failure(self) -> None:
        jobs = _all_gates("success")
        jobs += [
            _job("Tests (Split)", "failure", attempt=1),
            _job("Tests (Split)", "success", attempt=1),
        ]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert "Tests (Split)" in report

    def test_docs_only_snapshot_is_success(self) -> None:
        # Docs-only: skippable gates skip, strict gates still succeed.
        jobs = [_job(g, "success") for g in STRICT_GATE_JOBS]
        jobs += [_job(g, "skipped") for g in SKIPPABLE_GATE_JOBS]
        code, _ = evaluate(jobs)
        assert code == EXIT_SUCCESS

    def test_effect_assertion_gate_is_strict_and_fails_closed(self) -> None:
        # RT-5 (OMN-14467): the deploy-trigger effect-assertion gate must be a
        # STRICT CI Summary gate so a reintroduced silent-skip cannot merge to
        # dev green. Assert it is registered STRICT AND that a red result fails
        # the required "CI Summary" context (fail-closed, in-PR).
        assert "Effect-Assertion Gate (RT-5)" in STRICT_GATE_JOBS
        jobs = [
            j
            for j in _all_gates("success")
            if j["name"] != "Effect-Assertion Gate (RT-5)"
        ]
        jobs.append(_job("Effect-Assertion Gate (RT-5)", "failure"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert "Effect-Assertion Gate (RT-5)" in report

    def test_retired_occ_contexts_are_absent_from_gate_registries(self) -> None:
        retired = {
            "occ-preflight / eligibility",
            "OCC Companion Merged Gate (OMN-15214)",
            "verify / verify",
            "occ-companion-effect / Publish occ-companion-effect command",
            "occ-autobind / outcome",
            "occ-autobind / mint status",
            "occ-companion-effect / mint status",
            "occ-autobind-manual-replay",
            "occ-companion-effect-manual-replay",
        }
        for registry in (
            STRICT_GATE_JOBS,
            SKIPPABLE_GATE_JOBS,
            EXPECTED_EXTERNAL_CONTEXTS,
            MEASURED_NOT_ENFORCED_CONTEXTS,
            EXTERNAL_SWEEP_EXCLUSIONS,
        ):
            assert not retired.intersection(registry)

    def test_deploy_agent_tests_gate_is_strict_and_fails_closed(self) -> None:
        # OMN-15378 AC3: scripts/deploy-agent/tests/ (201 tests) was wired to RUN
        # on PRs but into no aggregator — absent from dev's required set (only
        # "CI Summary") and absent from both gate lists here, so a RED run left
        # the required context green: the guard was advisory, code not mechanism.
        # It must be STRICT so absent/red/skipped all fail the required context.
        assert DEPLOY_AGENT_GATE in STRICT_GATE_JOBS

        # (a) red → FAILURE
        jobs = [j for j in _all_gates("success") if j["name"] != DEPLOY_AGENT_GATE]
        jobs.append(_job(DEPLOY_AGENT_GATE, "failure"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert DEPLOY_AGENT_GATE in report

        # (b) skipped → FAILURE (the caller job is unconditional in ci.yml, so a
        # skip means someone re-added an `if:`/path filter, not a legitimate
        # no-op).
        jobs = [j for j in _all_gates("success") if j["name"] != DEPLOY_AGENT_GATE]
        jobs.append(_job(DEPLOY_AGENT_GATE, "skipped"))
        code, _ = evaluate(jobs)
        assert code == EXIT_FAILURE

        # (c) absent from the run entirely → PENDING, never a vacuous SUCCESS.
        # This is the exact pre-fix state (the tests ran in their own workflow,
        # so they never appeared in ci.yml's job list); the poller converts
        # PENDING to FAILURE at its deadline.
        jobs = [j for j in _all_gates("success") if j["name"] != DEPLOY_AGENT_GATE]
        code, report = evaluate(jobs)
        assert code == EXIT_PENDING
        assert DEPLOY_AGENT_GATE in report

    @pytest.mark.parametrize(
        ("conclusion", "expected"),
        [
            ("success", EXIT_SUCCESS),
            ("failure", EXIT_FAILURE),
            ("skipped", EXIT_FAILURE),
            (None, EXIT_PENDING),
        ],
    )
    def test_node_migration_sync_gates_ci_summary(
        self, conclusion: str | None, expected: int
    ) -> None:
        gate = "node-migration-sync / node-migration-sync"
        assert gate in STRICT_GATE_JOBS
        jobs = [j for j in _all_gates() if j["name"] != gate]
        if conclusion is not None:
            jobs.append(_job(gate, conclusion))
        code, report = evaluate(jobs)
        assert code == expected, report
        if conclusion != "success":
            assert gate in report

    def test_node_migration_sync_is_called_unconditionally(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["node-migration-sync"]
        assert job["name"] == "node-migration-sync"
        assert job["uses"] == "./.github/workflows/node-migration-sync.yml"
        assert job["secrets"] == "inherit"
        assert job["if"] == DRAFT_IF
        assert "needs" not in job
        assert job.get("continue-on-error", False) is False

        manifest = _load_workflow(REPO_ROOT / ".github/required-checks.yaml")
        gate = "node-migration-sync / node-migration-sync"
        declaration = next(row for row in manifest["gates"] if row["name"] == gate)
        assert declaration["mode"] == "REQUIRED"
        # The draft skip only (OMN-26815); the draft rule test refuses any other.
        assert declaration["skip_semantics"] == "neutral_ok"
        assert "OMN-26815" in declaration["rationale"]
        assert declaration["workflow"] == "ci.yml"
        assert declaration["reusable_workflow"] == "node-migration-sync.yml"
        assert declaration["job_path"] == ["node-migration-sync", "node-migration-sync"]

        called = _load_workflow(REPO_ROOT / ".github/workflows/node-migration-sync.yml")
        assert called.get(True, called.get("on")) == {"workflow_call": None}
        # A called workflow sees the caller's github.workflow: inheriting its
        # concurrency key with cancel-in-progress would cancel the parent CI.
        assert "concurrency" not in called
        sync = called["jobs"]["node-migration-sync"]
        assert sync["name"] == "node-migration-sync"
        assert "if" not in sync
        assert "needs" not in sync
        assert sync.get("continue-on-error", False) is False
        assert any(
            "bash scripts/sync-node-migrations.sh --check" in step.get("run", "")
            and 'exit "${rc}"' in step["run"]
            and not step.get("continue-on-error", False)
            for step in sync["steps"]
        )

    def test_node_migration_discovery_regressions_run_unconditionally(self) -> None:
        called = _load_workflow(REPO_ROOT / ".github/workflows/node-migration-sync.yml")
        logic = called["jobs"]["deployed-migration-tree-sync-logic"]
        assert "if" not in logic
        assert "needs" not in logic
        assert logic.get("continue-on-error", False) is False
        regression = next(
            step
            for step in logic["steps"]
            if "tests/unit/migrations/test_node_migration_discovery.py"
            in step.get("run", "")
        )
        assert "if" not in regression
        assert regression.get("continue-on-error", False) is False
        assert regression["run"].strip() == (
            "uv run --frozen pytest "
            "tests/unit/migrations/test_node_migration_discovery.py "
            "-q -p no:cacheprovider"
        )

        gate = "node-migration-sync / deployed-migration-tree-sync-logic"
        code, report = evaluate([*_all_gates(), _job(gate, "failure")])
        assert code == EXIT_FAILURE, report
        assert gate in report

    def test_application_database_gate_is_strict_and_docs_only_gated(self) -> None:
        """OMN-15361 source and rebuilt-Docker controls must gate CI Summary.

        This test was originally ``..._is_strict_and_unconditional`` and pinned
        ``"if" not in workflow_job`` — the job ran on literally every diff.
        OMN-16661 traded that unconditionality for a docs_only skip (a Markdown
        diff cannot move a DB classification / schema / RLS / role / topology
        proof, and this job cost ~7 runner-minutes on every docs PR).

        What the test still guards is the property OMN-15361 actually cares
        about, and it is UNCHANGED: the gate is STRICT, and a `failure` fails
        `CI Summary` closed. The added `if:` may only ever produce `skipped`,
        and a `skipped` is admitted only while the `docs-only-marker` job
        succeeded — proven separately in
        ``TestDocsOnlySkipTierOmn16661::test_marker_absent_keeps_tier_strict``
        and ``::test_marker_never_admits_tier_failure``.
        """
        assert APPLICATION_DB_GATE in STRICT_GATE_JOBS
        jobs = [
            job for job in _all_gates("success") if job["name"] != APPLICATION_DB_GATE
        ]
        jobs.append(_job(APPLICATION_DB_GATE, "failure"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE
        assert APPLICATION_DB_GATE in report

        workflow_job = _load_workflow(CI_WORKFLOW)["jobs"][
            "application-database-domain-enforcement"
        ]
        assert workflow_job["name"] == APPLICATION_DB_GATE
        assert set(workflow_job["needs"]) == {"zone-filter"}
        if_expr = str(workflow_job["if"])
        # `always()` is load-bearing: with a non-empty `needs:` the IMPLICIT
        # job-level `if:` is `success()` over needs, which would let an upstream
        # failure skip this job (skip-vector 5). The ONLY skip path must be the
        # docs_only clause.
        assert if_expr.startswith(
            "${{ !github.event.pull_request.draft && always() &&"
        ), if_expr
        assert if_expr.endswith("needs.zone-filter.outputs.docs_only != 'true' }}"), (
            if_expr
        )


class TestGateNamesResolveToRealJobs:
    """Every gate name must be a job the poller can actually observe.

    The poller reads ``actions/runs/${RUN_ID}/jobs`` for ci.yml's OWN run, so a
    gate naming a job that ci.yml never produces (e.g. a job that lives in a
    separately-triggered workflow) is never present → PENDING forever → the
    required context fails closed at the deadline on EVERY PR. That is the
    failure mode of "just add the standalone workflow's job name to
    STRICT_GATE_JOBS", and it is what this test makes unshippable.
    """

    def test_every_gate_name_resolves_to_a_ci_yml_job(self) -> None:
        observable, remote_caller_prefixes = _observable_job_names(
            _load_workflow(CI_WORKFLOW)
        )

        for gate in (*STRICT_GATE_JOBS, *SKIPPABLE_GATE_JOBS):
            if gate in observable:
                continue
            caller = gate.split(" / ", 1)[0]
            assert caller in remote_caller_prefixes, (
                f"gate {gate!r} is not a name the jobs API can report for "
                "ci.yml's own run. A plain job reports its display name; a "
                "reusable caller reports '<caller display name> / <inner job>' "
                "and NEVER its own job id. A gate the poller cannot observe is "
                "absent forever → PENDING → the required 'CI Summary' context "
                "fails closed at its deadline on every PR. Observable names: "
                f"{sorted(observable)}"
            )

    def test_deploy_agent_gate_caller_is_unconditional(self) -> None:
        # A STRICT gate may never legitimately skip, so the caller job carries
        # no `needs:` and no `if:` but the draft rule's (OMN-15378, OMN-26815).
        job = _load_workflow(CI_WORKFLOW)["jobs"]["deploy-agent-tests"]
        assert job["name"] == "Deploy Agent Tests (OMN-15378)"
        assert job["uses"] == "./.github/workflows/deploy-agent-tests.yml"
        assert job["if"] == DRAFT_IF
        assert "needs" not in job

    def test_called_deploy_agent_workflow_does_not_self_trigger(self) -> None:
        # Self-triggering would double-run the suite on every PR (duplicate
        # producer) and re-open the path-filter blind spot the caller closes.
        called = _load_workflow(
            REPO_ROOT / ".github" / "workflows" / "deploy-agent-tests.yml"
        )
        # PyYAML parses the `on:` key as the boolean True (YAML 1.1).
        triggers = called.get(True, called.get("on"))
        assert isinstance(triggers, dict)
        assert "workflow_call" in triggers
        assert "pull_request" not in triggers
        assert "push" not in triggers
        assert "merge_group" not in triggers


class TestExternalContextAssertion:
    """OMN-15496 — cross-workflow contexts must gate the required rollup.

    Checks 1-3 above read ``actions/runs/${RUN_ID}/jobs``: ci.yml's OWN run. A
    check produced by any other workflow file is invisible to them, and
    ``omnibase_infra``'s ``dev`` requires exactly one context (``CI Summary``,
    ``strict=false``) — so those checks were enforced by neither layer.

    Every fixture here is an UNEDITED ``commits/{sha}/check-runs`` payload from a
    real merged ``dev`` PR, filtered to merge-time state
    (``started_at <= mergedAt``). No hand-built dict stands in for the API shape.
    """

    def test_red_before_the_real_incident_greened(self) -> None:
        """The exact false green this gate exists to prevent.

        PR #2555 merged 2026-07-30T04:25:09Z with ``CI Summary`` = success while
        ``deploy-gate / deploy-gate`` = failure on the same head SHA. All 53
        in-run jobs really were green, so the run-scoped checks CANNOT catch it —
        this is "exists but wrong", not a missing import.
        """
        jobs = _all_gates("success")
        # Pre-condition — the run-scoped verdict alone (i.e. this module's
        # behaviour before OMN-15496) is SUCCESS on that very head SHA.
        assert evaluate(jobs)[0] == EXIT_SUCCESS

        # ...and the payload really does carry the red, so the RED below is not
        # passing for some unrelated reason.
        deploy_gate = [
            row
            for row in _external_fixture("2555")
            if row["name"] == "deploy-gate / deploy-gate"
        ]
        assert [row["conclusion"] for row in deploy_gate] == ["failure"]

        code, report = evaluate(
            jobs,
            check_runs=_external_fixture("2555"),
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert "deploy-gate / deploy-gate" in report

    def test_falsification_control_tuple_entry_is_load_bearing(self) -> None:
        """Drop the context from BOTH layers and the SAME payload greens.

        Without this the RED above could be passing for an unrelated reason.

        OMN-18960 CHANGED THE SHAPE OF THIS CONTROL, and the change is the
        whole point of that ticket. Until layer 5 existed, dropping the name
        from ``EXPECTED_EXTERNAL_CONTEXTS`` alone was enough to green this
        payload — an unregistered red was invisible. That is now asserted
        below as a FAILURE, and isolating layer 4 takes a sweep waiver as
        well. The control still proves the same thing: the red is attributable
        to this context and nothing else.
        """
        remaining = tuple(
            c for c in HISTORICAL_EXTERNAL_CONTEXTS if c != "deploy-gate / deploy-gate"
        )
        assert len(remaining) == len(HISTORICAL_EXTERNAL_CONTEXTS) - 1

        # OMN-18960: un-registering the context no longer hides its red.
        code, report = evaluate(
            _all_gates("success"),
            check_runs=_external_fixture("2555"),
            external_contexts=remaining,
        )
        assert code == EXIT_FAILURE, report
        assert "deploy-gate / deploy-gate (failure)" in report

        # Isolate layer 4 by also waiving the name in layer 5.
        code, report = evaluate(
            _all_gates("success"),
            check_runs=_external_fixture("2555"),
            external_contexts=remaining,
            sweep_exclusions=_sweep_waiver("deploy-gate / deploy-gate"),
            # An exclusion needs a clock to judge its expiry against; without
            # one `active_sweep_exclusions` admits nothing, which is the
            # fail-closed reading the module applies to every missing clock.
            now=datetime.now(UTC),
        )
        assert code == EXIT_SUCCESS, report

    def test_absent_context_is_pending_never_success(self) -> None:
        """A context that never reports must not read as passing.

        Absence and success are indistinguishable to branch protection; that is
        the OMN-14456 AC4 hole. PENDING is converted to FAILURE by the caller's
        deadline.
        """
        payload = [
            row
            for row in _external_fixture("2567")
            if row["name"] != "URL Authority Gate"
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=payload,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_PENDING
        assert "URL Authority Gate" in report

    def test_missing_payload_is_pending_never_success(self) -> None:
        """A failed check-runs fetch must not green the gate."""
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=None,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_PENDING

    def test_still_running_context_is_pending(self) -> None:
        payload = [dict(row) for row in _external_fixture("2567")]
        for row in payload:
            if row["name"] == "CodeQL":
                row["status"] = "in_progress"
                row["conclusion"] = None
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=payload,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_PENDING

    def test_skipped_external_context_fails_closed(self) -> None:
        """`skipped` is not a pass for an external context (OMN-15057 vector)."""
        payload = [dict(row) for row in _external_fixture("2567")]
        for row in payload:
            if row["name"] == "URL Authority Gate":
                row["conclusion"] = "skipped"
        code, report = evaluate(
            _all_gates("success"),
            check_runs=payload,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert "URL Authority Gate" in report

    def test_no_external_contexts_means_no_assertion(self) -> None:
        """merge_group / workflow_dispatch have no PR-scoped context set."""
        code, _ = evaluate(_all_gates("success"), check_runs=None, external_contexts=())
        assert code == EXIT_SUCCESS

    def test_ci_workflow_trigger_includes_merge_group(self) -> None:
        """Queue entries must create the dev branch's required CI Summary."""
        triggers = _load_workflow(CI_WORKFLOW).get(True)
        assert isinstance(triggers, dict)
        assert "merge_group" in triggers

    def test_main_merge_group_succeeds_without_check_runs_file(
        self, tmp_path: Path
    ) -> None:
        """A green queue run has no PR-scoped external check-run payload.

        OMN-20147: a green queue run also carries the real-runtime boot, which
        is strict on merge_group only.
        """
        from scripts.ci import ci_summary_gate

        jobs = _all_gates("success") + [
            _job(ci_summary_gate.RUNTIME_BOOT_SMOKE_COMPOSE_GATE, "success")
        ]
        jobs_file = tmp_path / "jobs.json"
        jobs_file.write_text(json.dumps(jobs), encoding="utf-8")

        code = ci_summary_gate.main(
            [
                "--event-name",
                "merge_group",
                "--jobs-file",
                str(jobs_file),
            ]
        )

        assert code == EXIT_SUCCESS

    def test_latest_wins_resolution_matches_github(self) -> None:
        """A rerun's green supersedes the earlier red for the same name.

        Check-runs accumulate on a SHA forever, so "any red fails" would make
        every transient red permanent and delete rerun as a recovery path.
        Measured: that rule blocks 6 of the 16 sampled merged PRs, 5 of them on
        already-reruns-green contexts.
        """
        red_then_green = [
            {
                "name": "CodeQL",
                "status": "completed",
                "conclusion": "failure",
                "started_at": "2026-07-30T01:00:00Z",
                "id": 1,
            },
            {
                "name": "CodeQL",
                "status": "completed",
                "conclusion": "success",
                "started_at": "2026-07-30T02:00:00Z",
                "id": 2,
            },
        ]
        resolved = latest_check_run_by_name(red_then_green)
        assert resolved["CodeQL"].conclusion == "success"

        # ...and the reverse order still resolves to the LATEST, not the best.
        green_then_red = [dict(row) for row in red_then_green]
        green_then_red[0]["conclusion"] = "success"
        green_then_red[1]["conclusion"] = "failure"
        assert (
            latest_check_run_by_name(green_then_red)["CodeQL"].conclusion == "failure"
        )

    def test_external_contexts_disjoint_from_in_run_gates(self) -> None:
        """No context may be asserted on both surfaces.

        Asserting a name twice would double-count an ambiguous producer
        (OMN-15112).
        """
        overlap = set(EXPECTED_EXTERNAL_CONTEXTS) & {
            *STRICT_GATE_JOBS,
            *SKIPPABLE_GATE_JOBS,
        }
        assert overlap == set(), f"asserted on both surfaces: {sorted(overlap)}"

    def test_excluded_contexts_are_recorded_with_a_reason(self) -> None:
        """Exclusions are data, not silence — each carries its measurement."""
        assert MEASURED_NOT_ENFORCED_CONTEXTS
        for context, reason in MEASURED_NOT_ENFORCED_CONTEXTS.items():
            assert context not in EXPECTED_EXTERNAL_CONTEXTS
            assert len(reason) > 40, f"{context} needs a substantive reason"

    def test_no_wedge_replay_over_sixteen_merged_dev_prs(self) -> None:
        """The admitted tuple must not block PRs that legitimately merged.

        A required gate that reds on healthy PRs is worse than the hole it
        closes. Replaying the merge-time payload of every dev PR merged
        2026-07-29T23:04Z → 2026-07-30T14:54Z must yield exactly ONE block, and
        it must be the real defect (#2555, deploy-gate red at merge).
        """
        fixture = _load_external_fixture()
        blocked: dict[str, list[str]] = {}
        for pr, entry in fixture["pull_requests"].items():
            failures, unresolved = evaluate_external_contexts(
                entry["check_runs"], HISTORICAL_EXTERNAL_CONTEXTS
            )
            if failures or unresolved:
                blocked[pr] = failures + unresolved

        assert len(fixture["pull_requests"]) == 16
        assert blocked == {"2555": ["deploy-gate / deploy-gate"]}, (
            "seed membership changed the no-wedge profile. Re-measure per-context "
            "merge-time report rate over recent merged dev PRs before admitting a "
            f"context; got {blocked}"
        )

    def test_every_admitted_context_reported_on_every_sampled_pr(self) -> None:
        """Admission rule, enforced: 100% merge-time presence or it can wedge dev."""
        fixture = _load_external_fixture()
        missing: dict[str, list[str]] = {}
        for pr, entry in fixture["pull_requests"].items():
            observed = latest_check_run_by_name(entry["check_runs"])
            absent = [c for c in HISTORICAL_EXTERNAL_CONTEXTS if c not in observed]
            if absent:
                missing[pr] = absent
        assert missing == {}, (
            "a context absent from any sampled PR does not report on every PR "
            f"shape; requiring it burns the poll deadline and wedges dev: {missing}"
        )


class TestExternalAssertionIsWiredIntoCiYml:
    """A rule is not a mechanism — the gate must be load-bearing, not merely defined."""

    def test_poll_step_passes_check_runs_and_event_name(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]
        poll = next(
            s for s in job["steps"] if "Poll run jobs" in str(s.get("name", ""))
        )
        run = str(poll["run"])
        assert "--check-runs-file check_runs.json" in run
        assert '--event-name "${EVENT_NAME}"' in run
        assert "commits/${HEAD_SHA}/check-runs" in run
        # The verdict step owns pass/fail: it must NOT be continue-on-error, or
        # the assertion is decorative exactly like the report-only cascade step.
        assert poll.get("continue-on-error") is not True
        assert job["permissions"]["checks"] == "read"
        assert "HEAD_SHA" in poll["env"] and "EVENT_NAME" in poll["env"]

    def test_failed_check_runs_fetch_removes_the_file(self) -> None:
        """A stale check_runs.json from a previous iteration must never be reused."""
        job = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]
        poll = next(
            s for s in job["steps"] if "Poll run jobs" in str(s.get("name", ""))
        )
        run = str(poll["run"])
        assert run.count("rm -f check_runs.json") >= 2


class TestCascadeReportIsOutsideRequiredContext:
    """OMN-14909 telemetry must not weaken or delay the CI Summary verdict."""

    def test_ci_summary_has_no_warn_only_step(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]
        assert all("continue-on-error" not in step for step in job["steps"])
        assert all(
            "reason-graph" not in str(step.get("name", "")) for step in job["steps"]
        )

    def test_cascade_report_is_a_separate_advisory_job(self) -> None:
        jobs = _load_workflow(CI_WORKFLOW)["jobs"]
        report = jobs["ci-cascade-reason-graph"]
        assert report["name"] == CASCADE_REPORT_JOB
        assert report["needs"] == ["ci-summary"]
        assert report["if"] == "${{ !github.event.pull_request.draft && always() }}"
        assert report["continue-on-error"] is True
        assert report["runs-on"] == jobs["ci-summary"]["runs-on"]
        assert report["timeout-minutes"] == 10
        assert report["permissions"] == {
            "actions": "read",
            "checks": "read",
            "contents": "read",
        }

        summary_checkout = next(
            step
            for step in jobs["ci-summary"]["steps"]
            if step.get("name") == "Checkout (gate script)"
        )
        report_checkout = next(
            step
            for step in report["steps"]
            if step.get("name") == "Checkout (gate script)"
        )
        assert report_checkout == summary_checkout
        assert CASCADE_REPORT_JOB in SOFT_ALLOWLIST

    def test_advisory_marker_is_directly_above_continue_on_error(self) -> None:
        lines = CI_WORKFLOW.read_text(encoding="utf-8").splitlines()
        job_start = lines.index("  ci-cascade-reason-graph:")
        next_job = next(
            index
            for index in range(job_start + 1, len(lines))
            if re.fullmatch(r"  [a-z0-9][a-z0-9-]*:", lines[index])
        )
        continue_line = lines.index("    continue-on-error: true", job_start, next_job)
        assert re.search(r"#\s*advisory-ok:\s*OMN-\d+\s+\S", lines[continue_line - 1])


# --------------------------------------------------------------------------
# OMN-15532 — actor-conditional external contexts.
#
# ACTOR_CONDITIONAL_CONTEXTS is EMPTY as of OMN-16933. Its only entry was
# `gate / CodeRabbit Thread Check`: cr-thread-gate-caller.yml skipped the
# caller job for dependabot[bot], and because the context is the
# `caller-job / reusable-job` form the inner job never materialised — the
# check-run was ABSENT, not `skipped`. Absent burned the 90 min deadline and
# then failed closed against the SOLE required context on infra dev.
# CodeRabbit was removed entirely (operator ruling 2026-08-29) and both
# cr-thread-gate*.yml files are deleted.
#
# The MECHANISM is retained, so these tests are too — re-anchored off a
# SYNTHETIC registry entry (monkeypatched) rather than deleted with the
# CodeRabbit context. They still run against the real, unedited Dependabot
# payload from PR #2522 (head 2cdf352d), with one genuinely-asserted context
# removed from that payload to stand in for the absent case. AC1/AC2/AC3 keep
# their original meaning: the exempt actor resolves, a non-exempt author on
# the identical payload still blocks, and removing the registry entry puts the
# block back.
#
# A test that only asserted "the registry is empty" would let the mechanism
# rot silently until the next actor-scoped producer wedged a lane.
# --------------------------------------------------------------------------

DEPENDABOT_FIXTURE = (
    REPO_ROOT
    / "tests"
    / "ci"
    / "fixtures"
    / "omn15532_dependabot_pr2522_check_runs.json"
)

# The context deleted from the payload to synthesise the absent case. Any
# member of EXPECTED_EXTERNAL_CONTEXTS present in the fixture works; pinning
# index 0 keeps the choice mechanical rather than a hand-picked name that
# could drift out of the tuple.
STAND_IN_CONTEXT = EXPECTED_EXTERNAL_CONTEXTS[0]

SYNTHETIC_REGISTRY: dict[str, tuple[str, ...]] = {
    STAND_IN_CONTEXT: ("dependabot[bot]",)
}


def _dependabot_check_runs() -> list[dict[str, Any]]:
    """Real, unedited check-runs from Dependabot PR #2522 (head 2cdf352d)."""
    return list(json.loads(DEPENDABOT_FIXTURE.read_text())["check_runs"])


def _payload_missing_stand_in() -> list[dict[str, Any]]:
    """The same real payload with STAND_IN_CONTEXT deleted — the absent case."""
    return [r for r in _dependabot_check_runs() if r["name"] != STAND_IN_CONTEXT]


class TestActorConditionalExternalContexts:
    def test_live_registry_is_empty(self) -> None:
        """The shipped registry claims no exemption for anyone."""
        assert ACTOR_CONDITIONAL_CONTEXTS == {}

    def test_real_payload_is_complete_without_any_exemption(self) -> None:
        """Guard the premise: with CodeRabbit gone the real Dependabot payload
        satisfies every asserted external context on its own, so nothing in
        this file is silently leaning on an exemption that no longer exists."""
        names = {str(r["name"]) for r in _dependabot_check_runs()}
        assert [c for c in HISTORICAL_EXTERNAL_CONTEXTS if c not in names] == []

    def test_stand_in_payload_isolates_one_absence(self) -> None:
        """Guard the synthetic premise: exactly one asserted context is absent."""
        names = {str(r["name"]) for r in _payload_missing_stand_in()}
        absent = [c for c in HISTORICAL_EXTERNAL_CONTEXTS if c not in names]
        assert absent == [STAND_IN_CONTEXT]

    def test_exempt_actor_is_not_wedged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC1 — an absent-context payload resolves for the exempted actor."""
        import scripts.ci.ci_summary_gate as gate_mod

        monkeypatch.setattr(gate_mod, "ACTOR_CONDITIONAL_CONTEXTS", SYNTHETIC_REGISTRY)
        code, report = evaluate(
            _all_gates("success"),
            check_runs=_payload_missing_stand_in(),
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            # OMN-18979: this class exercises the LAYER 4 actor rule, on a
            # 2026-08 fixture that predates the layer-5 measurement window
            # and carries by-design-skipped names the shipped registry does
            # not cover. Layer 5 is turned off explicitly so the assertion
            # below is about the actor rule and nothing else.
            sweep_external=False,
            pr_author="dependabot[bot]",
        )
        assert code == EXIT_SUCCESS, report

    def test_same_payload_still_blocks_a_non_exempt_author(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2 — the control that matters: the exemption must not leak."""
        import scripts.ci.ci_summary_gate as gate_mod

        monkeypatch.setattr(gate_mod, "ACTOR_CONDITIONAL_CONTEXTS", SYNTHETIC_REGISTRY)
        code, report = evaluate(
            _all_gates("success"),
            check_runs=_payload_missing_stand_in(),
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
            # OMN-18979: this class exercises the LAYER 4 actor rule, on a
            # 2026-08 fixture that predates the layer-5 measurement window
            # and carries by-design-skipped names the shipped registry does
            # not cover. Layer 5 is turned off explicitly so the assertion
            # below is about the actor rule and nothing else.
            sweep_external=False,
            pr_author="jonahgabriel",
        )
        assert code == EXIT_PENDING, report
        assert STAND_IN_CONTEXT in report

    def test_absent_pr_author_enforces_everything(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forgotten --pr-author must enforce, never exempt."""
        import scripts.ci.ci_summary_gate as gate_mod

        monkeypatch.setattr(gate_mod, "ACTOR_CONDITIONAL_CONTEXTS", SYNTHETIC_REGISTRY)
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=_payload_missing_stand_in(),
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
            # OMN-18979: this class exercises the LAYER 4 actor rule, on a
            # 2026-08 fixture that predates the layer-5 measurement window
            # and carries by-design-skipped names the shipped registry does
            # not cover. Layer 5 is turned off explicitly so the assertion
            # below is about the actor rule and nothing else.
            sweep_external=False,
            pr_author=None,
        )
        assert code == EXIT_PENDING

    def test_exemption_entry_is_load_bearing(self) -> None:
        """AC3 — falsification control.

        The SHIPPED registry is empty, so the same payload and the same actor
        must block. Without this, AC1's green could come from the fixture
        rather than from the exemption.
        """
        code, report = evaluate(
            _all_gates("success"),
            check_runs=_payload_missing_stand_in(),
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
            # OMN-18979: this class exercises the LAYER 4 actor rule, on a
            # 2026-08 fixture that predates the layer-5 measurement window
            # and carries by-design-skipped names the shipped registry does
            # not cover. Layer 5 is turned off explicitly so the assertion
            # below is about the actor rule and nothing else.
            sweep_external=False,
            pr_author="dependabot[bot]",
        )
        assert code == EXIT_PENDING, report
        assert STAND_IN_CONTEXT in report

    def test_exemption_drops_only_that_one_context(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exemption must not quietly widen."""
        import scripts.ci.ci_summary_gate as gate_mod

        monkeypatch.setattr(gate_mod, "ACTOR_CONDITIONAL_CONTEXTS", SYNTHETIC_REGISTRY)
        pruned = applicable_external_contexts(
            EXPECTED_EXTERNAL_CONTEXTS, "dependabot[bot]"
        )
        assert set(EXPECTED_EXTERNAL_CONTEXTS) - set(pruned) == {STAND_IN_CONTEXT}

    def test_live_registry_prunes_nothing(self) -> None:
        """With the shipped (empty) registry, no actor gets anything dropped."""
        for actor in ("dependabot[bot]", "jonahgabriel"):
            pruned = applicable_external_contexts(EXPECTED_EXTERNAL_CONTEXTS, actor)
            assert set(pruned) == set(EXPECTED_EXTERNAL_CONTEXTS)

    def test_registry_keys_are_asserted_contexts(self) -> None:
        """AC4 — cannot exempt a context that was never asserted."""
        for context in ACTOR_CONDITIONAL_CONTEXTS:
            assert context in EXPECTED_EXTERNAL_CONTEXTS, context
        for context in SYNTHETIC_REGISTRY:
            assert context in EXPECTED_EXTERNAL_CONTEXTS, context

    def test_registry_actors_are_concrete_logins(self) -> None:
        """AC4 — no wildcard/empty actor may blanket-disable a context."""
        for context, actors in {
            **ACTOR_CONDITIONAL_CONTEXTS,
            **SYNTHETIC_REGISTRY,
        }.items():
            assert actors, f"{context} declares an empty actor tuple"
            for actor in actors:
                assert actor.strip(), f"{context} declares a blank actor"
                assert actor not in {"*", "all"}, f"{context} declares wildcard {actor}"

    def test_a_failing_context_still_fails_for_an_exempt_actor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exemption is applicability, not a bypass: reds still block."""
        import scripts.ci.ci_summary_gate as gate_mod

        monkeypatch.setattr(gate_mod, "ACTOR_CONDITIONAL_CONTEXTS", SYNTHETIC_REGISTRY)
        rows = _payload_missing_stand_in()
        target = next(c for c in EXPECTED_EXTERNAL_CONTEXTS if c != STAND_IN_CONTEXT)
        hit = False
        for row in rows:
            if row["name"] == target:
                row["conclusion"] = "failure"
                hit = True
        assert hit, f"{target} absent from the fixture; pick another control"
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
            # OMN-18979: this class exercises the LAYER 4 actor rule, on a
            # 2026-08 fixture that predates the layer-5 measurement window
            # and carries by-design-skipped names the shipped registry does
            # not cover. Layer 5 is turned off explicitly so the assertion
            # below is about the actor rule and nothing else.
            sweep_external=False,
            pr_author="dependabot[bot]",
        )
        assert code == EXIT_FAILURE, report

    def test_ci_yml_passes_pr_author(self) -> None:
        """AC5 — a rule is not a mechanism: the wiring must exist in ci.yml."""
        job = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]
        poll = next(
            s for s in job["steps"] if "Poll run jobs" in str(s.get("name", ""))
        )
        assert '--pr-author "${PR_AUTHOR:-}"' in str(poll["run"])
        assert "PR_AUTHOR" in poll["env"]


# --------------------------------------------------------------------------
# OMN-15979 — "Integration Test Removal Gate" (OMN-8732) admitted as an
# external context.
#
# Same residual class as OMN-15496: the job's own header says "No override
# mechanism", but before this admission it was reachable by neither branch
# protection (dev requires only `CI Summary`) nor this poller — grep for
# "integration test removal|test-removal" over the pre-OMN-15979 module
# returned nothing. PR #2720 merged 2026-08-11T04:47:58Z with this context
# `failure`.
# --------------------------------------------------------------------------

ITRG_CONTEXT = "Integration Test Removal Gate"

OMN15979_FIXTURE = (
    REPO_ROOT
    / "tests"
    / "ci"
    / "fixtures"
    / "omn15979_merge_time_external_check_runs.json"
)


def _load_omn15979_fixture() -> dict[str, Any]:
    loaded = json.loads(OMN15979_FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _omn15979_check_runs(pr: str) -> list[dict[str, object]]:
    """Merge-time external check-runs for one real merged dev PR (OMN-15979 window)."""
    entry = _load_omn15979_fixture()["pull_requests"][pr]
    runs = entry["check_runs"]
    assert isinstance(runs, list) and runs
    return [dict(row) for row in runs]


class TestIntegrationTestRemovalGateExternalContext:
    """OMN-15979 — admission proof + regression fixture for ITRG."""

    def test_context_is_admitted(self) -> None:
        assert ITRG_CONTEXT in EXPECTED_EXTERNAL_CONTEXTS

    def test_every_sampled_pr_reports_the_full_expected_set(self) -> None:
        """Admission rule, enforced: 100% merge-time presence over this window too.

        Same check as OMN-15496's ``test_every_admitted_context_reported_on_
        every_sampled_pr``, replayed against the OMN-15979 window (#2705…#2720)
        rather than the OMN-15496 window (#2546…#2567) — two independent
        16-PR samples, not one restated.
        """
        fixture = _load_omn15979_fixture()
        missing: dict[str, list[str]] = {}
        for pr, entry in fixture["pull_requests"].items():
            observed = latest_check_run_by_name(entry["check_runs"])
            absent = [c for c in HISTORICAL_EXTERNAL_CONTEXTS if c not in observed]
            if absent:
                missing[pr] = absent
        assert missing == {}, (
            "a context absent from any PR in the OMN-15979 sample window does "
            f"not report on every PR shape: {missing}"
        )

    def test_no_wedge_replay_over_this_window(self) -> None:
        """Replaying the current window must block exactly the real red.

        16 dev PRs merged 2026-08-09T23:11:14Z → 2026-08-11T04:47:58Z
        (#2705…#2720): every context in :data:`EXPECTED_EXTERNAL_CONTEXTS` must
        resolve green on 15 of them and the block must be exactly #2720 on
        exactly ``Integration Test Removal Gate`` — not deploy-gate, not verify,
        not a second, unrelated context riding along.
        """
        fixture = _load_omn15979_fixture()
        blocked: dict[str, list[str]] = {}
        for pr, entry in fixture["pull_requests"].items():
            failures, unresolved = evaluate_external_contexts(
                entry["check_runs"], HISTORICAL_EXTERNAL_CONTEXTS
            )
            if failures or unresolved:
                blocked[pr] = failures + unresolved

        assert len(fixture["pull_requests"]) == 16
        assert blocked == {"2720": [ITRG_CONTEXT]}, (
            "seed membership changed the no-wedge profile for the OMN-15979 "
            f"window; got {blocked}"
        )

    def test_red_at_merge_blocks_the_real_pr(self) -> None:
        """Live proof: #2720's real payload must FAIL the required rollup.

        This is the exact PR the ticket's evidence cites as merging past a red
        ``Integration Test Removal Gate`` — replayed here to prove that, with
        this entry wired, the identical payload would have been blocked
        end-to-end rather than merged.
        """
        jobs = _all_gates("success")
        # Pre-condition: the run-scoped verdict alone is SUCCESS on this head —
        # the in-run jobs are unaffected, so only the external assertion can
        # catch this.
        assert evaluate(jobs)[0] == EXIT_SUCCESS

        payload = _omn15979_check_runs("2720")
        itrg_rows = [row for row in payload if row["name"] == ITRG_CONTEXT]
        assert [row["conclusion"] for row in itrg_rows] == ["failure"]

        code, report = evaluate(
            jobs,
            check_runs=payload,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert ITRG_CONTEXT in report

    def test_falsification_control_tuple_entry_is_load_bearing(self) -> None:
        """Drop the context from BOTH layers and the SAME real-red payload greens.

        Without this, the FAILURE above could come from an unrelated context
        (e.g. ``verify / verify``'s early reruns) rather than from ITRG itself.

        OMN-18960 changed this control's shape for the reason recorded on the
        sibling control in ``TestExternalContextAssertion``: un-registering a
        red context used to green it, and now does not.
        """
        remaining = tuple(c for c in HISTORICAL_EXTERNAL_CONTEXTS if c != ITRG_CONTEXT)
        assert len(remaining) == len(HISTORICAL_EXTERNAL_CONTEXTS) - 1

        code, report = evaluate(
            _all_gates("success"),
            check_runs=_omn15979_check_runs("2720"),
            external_contexts=remaining,
        )
        assert code == EXIT_FAILURE, report
        assert f"{ITRG_CONTEXT} (failure)" in report

        code, report = evaluate(
            _all_gates("success"),
            check_runs=_omn15979_check_runs("2720"),
            external_contexts=remaining,
            sweep_exclusions=_sweep_waiver(ITRG_CONTEXT),
            now=datetime.now(UTC),
        )
        assert code == EXIT_SUCCESS, report

    def test_synthetic_red_flips_a_clean_pr_to_failure(self) -> None:
        """AC — a synthetic red on an otherwise-clean real PR flips the verdict.

        Starts from PR #2719's genuinely all-green merge-time payload, flips
        only ``Integration Test Removal Gate`` to ``failure`` in place (the
        rest of the real payload is untouched), and asserts CI Summary's
        verdict flips from SUCCESS to FAILURE — and back to SUCCESS once the
        synthetic row is reverted. This is the fixture the ticket's AC calls
        for: a synthetic red proven to flip the verdict once wired.
        """
        clean_payload = _omn15979_check_runs("2719")
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=clean_payload,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_SUCCESS

        reddened = [dict(row) for row in clean_payload]
        flipped = False
        for row in reddened:
            if row["name"] == ITRG_CONTEXT:
                row["conclusion"] = "failure"
                flipped = True
        assert flipped, "fixture no longer carries an ITRG row to synthetically redden"

        code, report = evaluate(
            _all_gates("success"),
            check_runs=reddened,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert ITRG_CONTEXT in report

    def test_measurement_windows_are_disjoint_from_the_original_seed(self) -> None:
        """Guard the premise: this is a second independent sample, not a restatement.

        If the two fixtures ever collapsed onto the same PR set, the "two
        independent windows" claim in the module docstring would be false.
        """
        omn15496_prs = set(_load_external_fixture()["pull_requests"])
        omn15979_prs = set(_load_omn15979_fixture()["pull_requests"])
        assert omn15496_prs.isdisjoint(omn15979_prs)
        assert len(omn15979_prs) == 16


# --------------------------------------------------------------------------
# OMN-16216 — draft-state CI admission gate (mirrors onex_change_control PR
# #6686 / OMN-15731). omnibase_infra's own `ci:ready` label-gate pilot
# (OMN-15731, infra#2693) was still OPEN/unmerged when this ticket was built
# -- there was nothing merged to "migrate from" the way OCC's #6216 -> #6686
# revision had. This class instead ships BOTH admission arms in one PR:
# native PR draft state as the PRIMARY signal, `ci:ready` retained as a
# transition-window dual-accept fallback for forward compatibility with
# #2693 (or any future equivalent), even though no producer of that label
# currently exists on this repo's live dev.
#
# `test-parallel` (the heavy split-matrix run, the actual expensive workload)
# is the load-bearing target. The trap this pins (AC(b) on OMN-16216):
# `tests-gate` ("CI Tests Gate", a STRICT_GATE_JOBS member) already treats a
# `skipped` test-parallel result as pass for the pre-existing docs-only
# exemption. Without the fix below, a draft, non-docs-only PR would hit that
# exact same skip-is-pass path and read CI Summary = SUCCESS with zero tests
# run. `deploy-gate`, `codeql`, and `hostile-review` are also gated -- each
# verified against its own fail-closed (or non-gating) path per the module
# docstring's OMN-15496 external-context mechanism, not asserted blind.
# --------------------------------------------------------------------------


DEPLOY_GATE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "deploy-gate.yml"
SECURITY_SCAN_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "security-scan.yml"
HOSTILE_REVIEWER_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "hostile-reviewer.yml"


class TestDraftStateAdmissionGateOmn16216:
    def test_ci_yml_pull_request_trigger_includes_ready_for_review(self) -> None:
        """A draft->ready flip must re-evaluate the gate on the current head
        without requiring a new push (root brief invariant)."""
        workflow = _load_workflow(CI_WORKFLOW)
        # PyYAML's default (YAML 1.1) resolver parses the bare `on:` key as
        # the boolean True, not the string "on" -- this is not a typo.
        pr_trigger = workflow[True]["pull_request"]
        for event_type in ("labeled", "unlabeled", "ready_for_review"):
            assert event_type in pr_trigger["types"], (
                f"ci.yml pull_request.types is missing {event_type!r}; a "
                "label change or draft->ready flip would not retrigger the "
                "workflow"
            )

    def test_test_parallel_if_has_both_admission_arms_dual_accept(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["test-parallel"]
        condition = str(job["if"])
        assert "!github.event.pull_request.draft" in condition
        assert "contains(github.event.pull_request.labels.*.name, 'ci:ready')" in (
            condition
        )
        # Non-pull_request events (push, merge_group, workflow_dispatch) carry
        # no PR draft/label state and must remain unaffected.
        assert "github.event_name != 'pull_request'" in condition
        # Main-boundary carve-out (CLAUDE.md rule 4): the dev->main promotion
        # boundary is never narrowed, so any PR targeting main must run the
        # full fleet unconditionally regardless of draft/ci:ready state.
        assert "github.base_ref != 'dev'" in condition
        # Both arms sit inside the same top-level `||` group, not nested
        # under an `&&` that would make one a precondition for the other.
        or_clause_start = condition.index("(github.event_name")
        or_clause = condition[or_clause_start:]
        assert or_clause.count("||") >= 3, (
            "expected a flat OR chain (event_name / base_ref / !draft / "
            f"ci:ready) -- got: {or_clause}"
        )

    def test_tests_gate_distinguishes_docs_only_skip_from_admission_skip(
        self,
    ) -> None:
        """The mechanism that closes the AC(b) trap must exist in ci.yml, not
        just in this poller's already-generic STRICT-gate failure path."""
        job = _load_workflow(CI_WORKFLOW)["jobs"]["tests-gate"]
        step = next(
            s
            for s in job["steps"]
            if "Check test matrix results" in str(s.get("name", ""))
        )
        run = str(step["run"])
        env = step["env"]
        assert "DOCS_ONLY" in env
        assert "ADMITTED" in env
        assert "!github.event.pull_request.draft" in str(env["ADMITTED"])
        assert "github.base_ref != 'dev'" in str(env["ADMITTED"])
        assert '[ "$DOCS_ONLY" = "true" ]' in run
        assert '[ "$ADMITTED" != "true" ]' in run
        # The admission-skip branch must exit non-zero (fail closed), distinct
        # from the docs-only branch which must not.
        assert "exit 1" in run
        assert "zone-filter" in job["needs"]

    def test_unadmitted_skip_reported_as_ci_tests_gate_failure_fails_closed(
        self,
    ) -> None:
        """Simulates the exact live outcome once tests-gate's bash exits 1 for
        an admission-skip: "CI Tests Gate" reports `failure`, and the
        poller's pre-existing (unmodified) STRICT-gate logic must fail the
        whole summary closed -- proving no new poller mechanism was needed."""
        gates = _all_gates("success")
        for gate in gates:
            if gate["name"] == "CI Tests Gate":
                gate["conclusion"] = "failure"
        code, report = evaluate(gates + [_job("Detect Changes", "success")])
        assert code == EXIT_FAILURE, report
        assert "CI Tests Gate" in report

    def test_docs_only_skip_is_still_success(self) -> None:
        """Control: the pre-existing docs-only exemption must be unaffected --
        "CI Tests Gate" reporting `success` (as it does when the bash
        script's docs-only branch completes without exiting 1) still
        passes."""
        code, report = evaluate(
            _all_gates("success") + [_job("Detect Changes", "success")]
        )
        assert code == EXIT_SUCCESS, report

    def test_deploy_gate_job_if_has_both_admission_arms(self) -> None:
        workflow = _load_workflow(DEPLOY_GATE_WORKFLOW)
        job = workflow["jobs"]["deploy-gate"]
        condition = str(job["if"])
        assert "!github.event.pull_request.draft" in condition
        assert "contains(github.event.pull_request.labels.*.name, 'ci:ready')" in (
            condition
        )
        assert "github.event_name != 'pull_request'" in condition
        assert "github.base_ref != 'dev'" in condition
        for event_type in ("labeled", "unlabeled", "ready_for_review"):
            assert event_type in workflow[True]["pull_request"]["types"]
        # "deploy-gate / deploy-gate" must stay a registered external context
        # so a skip fails closed via the EXPECTED_EXTERNAL_CONTEXTS path.
        assert "deploy-gate / deploy-gate" in EXPECTED_EXTERNAL_CONTEXTS

    def test_codeql_job_if_has_both_admission_arms(self) -> None:
        workflow = _load_workflow(SECURITY_SCAN_WORKFLOW)
        job = workflow["jobs"]["codeql"]
        condition = str(job["if"])
        assert "!github.event.pull_request.draft" in condition
        assert "contains(github.event.pull_request.labels.*.name, 'ci:ready')" in (
            condition
        )
        assert "github.event_name != 'pull_request'" in condition
        assert "github.base_ref != 'dev'" in condition
        for event_type in ("labeled", "unlabeled", "ready_for_review"):
            assert event_type in workflow[True]["pull_request"]["types"]
        assert "CodeQL" in EXPECTED_EXTERNAL_CONTEXTS

    def test_hostile_review_job_if_has_both_admission_arms(self) -> None:
        workflow = _load_workflow(HOSTILE_REVIEWER_WORKFLOW)
        job = workflow["jobs"]["hostile-review"]
        condition = str(job["if"])
        assert "!github.event.pull_request.draft" in condition
        assert "contains(github.event.pull_request.labels.*.name, 'ci:ready')" in (
            condition
        )
        assert "github.event_name != 'pull_request'" in condition
        assert "github.base_ref != 'dev'" in condition
        for event_type in ("labeled", "unlabeled", "ready_for_review"):
            assert event_type in workflow[True]["pull_request"]["types"]
        # Hostile Review Gate is deliberately absent from every gating
        # surface -- pure runner-cost win, not a fail-closed claim.
        assert "Hostile Review Gate" not in STRICT_GATE_JOBS
        assert "Hostile Review Gate" not in SKIPPABLE_GATE_JOBS
        assert "Hostile Review Gate" not in EXPECTED_EXTERNAL_CONTEXTS

    def test_red_control_pre_migration_test_parallel_shape_had_no_draft_arm(
        self,
    ) -> None:
        """RED-before control: pins that the pre-OMN-16216 `test-parallel`
        condition string had no draft-state clause at all -- a draft PR was
        previously ADMITTED (main/non-dev events aside) purely because no
        admission gate existed. This is the state this ticket replaces; it is
        not a live assertion against ci.yml (which now has the arm) -- it
        pins the pre-migration string so a future revert is caught by drift,
        not by eyeballing history."""
        pre_migration_condition = (
            "needs.occ-preflight.result == 'success' && "
            "(needs.zone-filter.outputs.docs_only != 'true')"
        )
        assert "!github.event.pull_request.draft" not in pre_migration_condition
        live_condition = str(_load_workflow(CI_WORKFLOW)["jobs"]["test-parallel"]["if"])
        assert live_condition != pre_migration_condition, (
            "live ci.yml test-parallel condition must have moved past the "
            "pre-migration shape captured above"
        )


class TestDocsOnlySkipTierOmn16661:
    """OMN-16661: the docs-only skip tier.

    Operator ruling: a Markdown / badge / README PR must not pay for the heavy
    code-verification suite, while the doc gates keep running. Measured on the
    real merged docs-only PR #2906 (head ``0c86fd00``, files = ``docker/README.md``
    + ``docs/**`` — the paths as they existed then; both trees were migrated out of
    this repo by OMN-16607): **350 runner-minutes**, the heaviest docs-only PR cost
    in the registry. The five jobs in this tier are Pydantic-round-trip / DB-schema /
    effect-shape proofs over ``src/`` + Docker — none can change verdict when only
    Markdown moved.

    WHY A MARKER JOB, not ``needs.zone-filter.outputs.docs_only``
    ------------------------------------------------------------
    omnibase_core's OMN-16625 pilot gated its ``quality-gate`` aggregator by
    adding ``needs: [zone-filter]`` and reading the output. That is unavailable
    here: ``ci-summary`` is a NO-``needs`` poller *on purpose* (OMN-14127 — a
    ``needs``-gated job gets no check-run until its needs terminalize, which is
    precisely how the old gate went ABSENT under fleet saturation and wedged PRs
    BLOCKED with 0 failing / 0 pending), and job OUTPUTS do not appear in the
    ``actions/runs/{id}/jobs`` payload the poller reads. A JOB does appear —
    hence ``docs-only-marker``.

    FAIL-CLOSED BY CONSTRUCTION: only a marker that actually RAN and concluded
    ``success`` relaxes anything. Absent / in_progress / skipped / cancelled /
    failure all mean "not docs-only", which is the default on every ordinary
    code PR because the marker's own ``if:`` is false there.
    """

    def test_tier_is_subset_of_strict_gates(self) -> None:
        """A tier member must stay STRICT so it is only CONDITIONALLY relaxed.

        If a name were dropped from ``STRICT_GATE_JOBS`` while staying in the
        tier it would become permanently skippable on every diff — the exact
        silent-bypass shape this design exists to avoid.
        """
        assert set(DOCS_ONLY_SKIPPABLE_GATE_JOBS) <= set(STRICT_GATE_JOBS)
        assert not (set(DOCS_ONLY_SKIPPABLE_GATE_JOBS) & set(SKIPPABLE_GATE_JOBS))

    def _snapshot(self, tier_conclusion: str) -> list[dict[str, object]]:
        jobs = [
            _job(
                g, tier_conclusion if g in DOCS_ONLY_SKIPPABLE_GATE_JOBS else "success"
            )
            for g in STRICT_GATE_JOBS
        ]
        jobs += [_job(g, "success") for g in SKIPPABLE_GATE_JOBS]
        return jobs

    def test_marker_success_admits_tier_skip(self) -> None:
        jobs = self._snapshot("skipped")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "success"))
        code, report = evaluate(jobs)
        assert code == EXIT_SUCCESS, report

    def test_marker_absent_keeps_tier_strict(self) -> None:
        """The default on every ordinary code PR: nothing is relaxed."""
        code, report = evaluate(self._snapshot("skipped"))
        assert code == EXIT_FAILURE, report

    def test_marker_skipped_keeps_tier_strict(self) -> None:
        """A ``skipped`` marker is NOT the docs-only signal — only success is."""
        jobs = self._snapshot("skipped")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "skipped"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_marker_in_progress_keeps_tier_strict(self) -> None:
        """A marker still in flight must not relax anything mid-poll."""
        jobs = self._snapshot("skipped")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, None, status="in_progress"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_marker_cancelled_keeps_tier_strict(self) -> None:
        """Runner loss / timeout is not a docs-only proof."""
        jobs = self._snapshot("skipped")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "cancelled"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_marker_never_admits_tier_failure(self) -> None:
        """Docs-only widens the accepted set to {success, skipped} — no further.

        A tier job that RAN and FAILED on a docs-only diff is a real signal and
        must still fail the gate.
        """
        jobs = self._snapshot("failure")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "success"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_marker_does_not_relax_non_tier_strict_gate(self) -> None:
        """Per-name, never a blanket ``|| skipped`` (cf. OMN-15315).

        This is what keeps the doc / contract / evidence gates running on a
        docs-only diff — the half of the operator ruling that is not about
        saving minutes.
        """
        non_tier = next(
            g for g in STRICT_GATE_JOBS if g not in DOCS_ONLY_SKIPPABLE_GATE_JOBS
        )
        jobs = [
            _job(g, "skipped" if g == non_tier else "success") for g in STRICT_GATE_JOBS
        ]
        jobs += [_job(g, "success") for g in SKIPPABLE_GATE_JOBS]
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "success"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report
        assert non_tier in report

    def test_report_discloses_the_relaxation(self) -> None:
        """Silent relaxation is how a skip tier becomes an unnoticed bypass."""
        jobs = self._snapshot("skipped")
        jobs.append(_job(DOCS_ONLY_MARKER_JOB, "success"))
        _, report = evaluate(jobs)
        assert "docs_only=true" in report
        assert "docs-only skip tier ACTIVE" in report

    def test_marker_job_exists_and_is_zone_filter_gated(self) -> None:
        """The marker's authority is ``zone-filter``, nothing else.

        Pinning the ``if:`` is what stops the marker degrading into a
        hand-settable bit: it may only succeed when the reusable zone-filter
        classified every changed path as ``EnumFileZone.DOCS``.
        """
        jobs = _load_workflow(CI_WORKFLOW)["jobs"]
        assert "docs-only-marker" in jobs, sorted(jobs)
        marker = jobs["docs-only-marker"]
        assert str(marker["name"]) == DOCS_ONLY_MARKER_JOB
        needs = marker["needs"]
        needs_list = [needs] if isinstance(needs, str) else list(needs)
        assert "zone-filter" in needs_list, needs_list
        if_expr = str(marker["if"])
        assert "needs.zone-filter.outputs.docs_only" in if_expr, if_expr
        assert "== 'true'" in if_expr, if_expr

    def test_tier_jobs_are_zone_filter_gated_in_ci_yml(self) -> None:
        """Every tier member must actually be able to skip, or the tier is a lie."""
        jobs = _load_workflow(CI_WORKFLOW)["jobs"]
        by_display = {
            str(defn.get("name", key)): (key, defn)
            for key, defn in jobs.items()
            if isinstance(defn, dict)
        }
        for display in DOCS_ONLY_SKIPPABLE_GATE_JOBS:
            assert display in by_display, f"{display!r} not found in ci.yml"
            key, defn = by_display[display]
            if_expr = str(defn.get("if", ""))
            assert "needs.zone-filter.outputs.docs_only != 'true'" in if_expr, (
                f"{key} is in the docs-only tier but its `if:` does not gate on "
                f"docs_only: {if_expr!r}"
            )
            needs = defn.get("needs")
            needs_list = [needs] if isinstance(needs, str) else list(needs or [])
            assert "zone-filter" in needs_list, f"{key} needs: {needs_list}"
            assert "occ-preflight" not in needs_list, needs_list

    def test_ci_summary_still_has_no_needs(self) -> None:
        """OMN-14127's load-bearing property must survive this change.

        The marker-job design exists precisely so this stays true — a
        ``needs``-gated poller is how the required context went absent and
        wedged PRs BLOCKED with 0 failing / 0 pending.
        """
        assert not _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"].get("needs")

    def test_doc_and_evidence_gates_are_not_in_the_tier(self) -> None:
        """The operator ruling keeps the doc gate; it only drops the heavy suites.

        These names are asserted OUT of the tier so a later edit cannot quietly
        widen it into the gates that must still run on a docs-only diff.
        """
        must_still_run = (
            "Lint",
            "ONEX Validators",
            "Contract Compliance",
            "merge-hold-gate / evaluate",
            "Lockfile Registry Allowlist (OMN-16516)",
            "Lockfile CVE Scan (OMN-16228)",
            "Trivyignore Expiry Check (OMN-16229)",
            "Pin Reachability (OMN-15538)",
            "Dep Provenance Lineage Gate (OMN-15604)",
        )
        overlap = set(must_still_run) & set(DOCS_ONLY_SKIPPABLE_GATE_JOBS)
        assert not overlap, overlap


class TestSupersededSkipOnUnchangedHead:
    """OMN-18062 — a re-trigger ``skipped`` is not a verdict about the head.

    Live shape being pinned (onex_change_control#8709, 2026-09-08): ``gh pr
    edit`` fired a second ``guards.yml`` ``pull_request`` run with
    ``action == "edited"``; ``dep-provenance-gate``'s ``if:`` admits only
    ["opened","synchronize","reopened","ready_for_review"], so that run SKIPPED
    it and GitHub wrote a fresh ``skipped`` check-run onto the unchanged head 64
    seconds after the same job had reported ``success``. ``CI Summary`` read the
    newest row and failed closed; a re-run could not clear it, only a new head.

    The reachable shape in THIS repo is ``security-scan.yml``'s ``CodeQL`` job,
    whose ``if:`` is draft/label-conditional while its workflow retriggers on
    ``labeled`` / ``unlabeled`` / ``ready_for_review``.

    Rows below are the real merge-time fixture for PR #2567 plus ONE appended
    row, so the API shape is not hand-built. Every relaxation is paired with a
    positive control that must still fail.
    """

    VICTIM = "CodeQL"
    T0 = "2026-07-30T00:00:00Z"
    T0_PLUS_64 = "2026-07-30T00:01:04Z"

    def _rows(
        self, conclusion: str | None, *, status: str = "completed"
    ) -> list[dict[str, object]]:
        payload = [dict(row) for row in _external_fixture("2567")]
        for row in payload:
            if row["name"] == self.VICTIM:
                row["started_at"] = self.T0
        payload.append(
            {
                "name": self.VICTIM,
                "status": status,
                "conclusion": conclusion,
                "started_at": self.T0_PLUS_64,
                "id": 10_000,
            }
        )
        return payload

    def test_victim_is_an_asserted_external_context(self) -> None:
        """Positive control on the fixture: the name is really asserted."""
        assert self.VICTIM in EXPECTED_EXTERNAL_CONTEXTS

    def test_skip_after_success_on_same_head_is_not_a_regression(self) -> None:
        """RED CONTROL: success at t0, skipped at t0+64s, same head."""
        rows = self._rows("skipped")
        assert latest_check_run_by_name(rows)[self.VICTIM].conclusion == "success"
        # HISTORICAL_EXTERNAL_CONTEXTS, not the full tuple: the #2567 fixture
        # predates POST_FIXTURE_WINDOW_CONTEXTS, whose absence would make this
        # PENDING for a reason unrelated to the skip under test.
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_SUCCESS

    def test_failure_after_success_on_same_head_still_fails(self) -> None:
        """POSITIVE CONTROL: a real verdict at t0+64s still wins on recency."""
        rows = self._rows("failure")
        assert latest_check_run_by_name(rows)[self.VICTIM].conclusion == "failure"
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert self.VICTIM in report

    def test_skipped_with_no_prior_conclusion_still_fails(self) -> None:
        """POSITIVE CONTROL: a name whose ONLY row is `skipped` fails closed."""
        payload = [
            dict(row) for row in _external_fixture("2567") if row["name"] != self.VICTIM
        ]
        payload.append(
            {
                "name": self.VICTIM,
                "status": "completed",
                "conclusion": "skipped",
                "started_at": self.T0_PLUS_64,
                "id": 10_001,
            }
        )
        code, report = evaluate(
            _all_gates("success"),
            check_runs=payload,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert self.VICTIM in report

    def test_in_progress_after_success_is_still_pending(self) -> None:
        """POSITIVE CONTROL: a live re-run stays PENDING, never stale-green."""
        rows = self._rows(None, status="in_progress")
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_PENDING
        assert self.VICTIM in report

    def test_filter_is_per_name(self) -> None:
        """A non-skipped row for one name cannot clear a skip on another."""
        rows: list[dict[str, object]] = [
            {
                "name": "a",
                "status": "completed",
                "conclusion": "success",
                "started_at": self.T0,
                "id": 1,
            },
            {
                "name": "b",
                "status": "completed",
                "conclusion": "skipped",
                "started_at": self.T0,
                "id": 2,
            },
        ]
        assert drop_superseded_non_verdicts(rows) == rows


class TestSupersededSkipIsPartitionedByHeadSha:
    """OMN-18062 follow-up — the head SHA partitions supersession.

    The original fix keyed :func:`drop_superseded_non_verdicts` on the context NAME
    alone. A ``success`` recorded on head A would then clear a ``skipped``
    recorded on head B, re-opening the skip-as-pass vector (OMN-15057 /
    OMN-14854) on the head actually being gated. That is unreachable through
    the sanctioned caller — it fetches ``commits/{sha}/check-runs`` for ONE
    head — but the safety rested on convention. These tests make it a property
    of the function.

    Rows are stamped, not rebuilt: the real #2567 merge-time payload carries no
    ``head_sha`` key, which is exactly the backward-compatible partition
    (``""``) the guard must preserve.
    """

    HEAD_A = "a" * 40
    HEAD_B = "b" * 40
    VICTIM = TestSupersededSkipOnUnchangedHead.VICTIM
    T0_PLUS_64 = TestSupersededSkipOnUnchangedHead.T0_PLUS_64

    def _rows_on_heads(
        self, first_head: str, second_head: str
    ) -> list[dict[str, object]]:
        rows = [
            {**row, "head_sha": first_head}
            for row in TestSupersededSkipOnUnchangedHead()._rows("skipped")
        ]
        rows[-1] = {**rows[-1], "head_sha": second_head}
        return rows

    def test_skip_on_a_different_head_is_not_superseded(self) -> None:
        """RED: success@headA + skipped@headB must FAIL, not read success."""
        rows = self._rows_on_heads(self.HEAD_A, self.HEAD_B)
        assert len(drop_superseded_non_verdicts(rows)) == len(rows)
        assert latest_check_run_by_name(rows)[self.VICTIM].conclusion == "skipped"
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=EXPECTED_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_FAILURE
        assert self.VICTIM in report

    def test_same_head_supersession_still_works(self) -> None:
        """POSITIVE CONTROL: the partition does not break the fix it guards."""
        rows = self._rows_on_heads(self.HEAD_A, self.HEAD_A)
        assert latest_check_run_by_name(rows)[self.VICTIM].conclusion == "success"
        code, _ = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
        )
        assert code == EXIT_SUCCESS

    def test_rows_without_a_head_sha_still_supersede(self) -> None:
        """POSITIVE CONTROL: rows carrying no ``head_sha`` share one partition,
        so a payload without head SHAs behaves exactly as it did before this
        guard — which is the shape of every real fixture in this file."""
        rows: list[dict[str, object]] = [
            {"name": "x", "status": "completed", "conclusion": "success"},
            {"name": "x", "status": "completed", "conclusion": "skipped"},
        ]
        assert [r["conclusion"] for r in drop_superseded_non_verdicts(rows)] == [
            "success"
        ]


class TestSkippedCallerRowSupersededByReusableRow:
    """OMN-20275 — a skipped reusable-workflow caller writes a BARE name.

    Live shape (omnibase_infra#4417, head 9e219e32): opened as a draft against
    dev, ``deploy-gate.yml``'s caller job was skipped and wrote ``deploy-gate``
    = skipped. ready_for_review re-ran it and the reusable wrote
    ``deploy-gate / deploy-gate`` = success. The names differ, so the bare skip
    stayed on the head and the layer-5 sweep failed CI Summary closed on it.
    The two rows below are that head's real rows.
    """

    HEAD = "9e219e32ade5ae1d258b529579799c31aaa98878"
    SKIPPED_CALLER: dict[str, object] = {
        "id": 110344935824,
        "name": "deploy-gate",
        "head_sha": HEAD,
        "status": "completed",
        "conclusion": "skipped",
        "started_at": "2026-10-01T11:21:51Z",
        "details_url": "https://github.com/OmniNode-ai/omnibase_infra/actions/runs/36854892989/job/110344935824",
    }
    REUSABLE: dict[str, object] = {
        "id": 110348422625,
        "name": "deploy-gate / deploy-gate",
        "head_sha": HEAD,
        "status": "completed",
        "conclusion": "success",
        "started_at": "2026-10-01T11:32:12Z",
        "details_url": "https://github.com/OmniNode-ai/omnibase_infra/actions/runs/36855974944/job/110348422625",
    }

    def _sweep(self, rows: list[dict[str, object]]) -> list[str]:
        failures, _in_flight, _swept, _excluded, _prov = evaluate_external_sweep(
            rows,
            expected=EXPECTED_EXTERNAL_CONTEXTS,
            in_run_names=frozenset(),
            self_name="CI Summary",
            exclusions={},
            events={},
            now=NOW,
        )
        return failures

    def test_reusable_verdict_drops_the_bare_caller_skip(self) -> None:
        """RED CONTROL: the #4417 pair no longer fails the sweep."""
        rows = [dict(self.SKIPPED_CALLER), dict(self.REUSABLE)]
        assert drop_superseded_non_verdicts(rows) == [self.REUSABLE]
        assert self._sweep(rows) == []

    def test_lone_bare_caller_skip_still_fails(self) -> None:
        """POSITIVE CONTROL: with no reusable row the skip still fails closed."""
        failures = self._sweep([dict(self.SKIPPED_CALLER)])
        assert failures == ["deploy-gate (skipped)"]

    def test_reusable_row_on_another_head_does_not_clear_the_skip(self) -> None:
        """POSITIVE CONTROL: supersession stays partitioned by head SHA."""
        rows = [dict(self.SKIPPED_CALLER), {**self.REUSABLE, "head_sha": "b" * 40}]
        assert len(drop_superseded_non_verdicts(rows)) == 2

    def test_bare_verdict_does_not_clear_a_reusable_skip(self) -> None:
        """POSITIVE CONTROL: one direction only."""
        rows = [
            {**self.SKIPPED_CALLER, "conclusion": "success"},
            {**self.REUSABLE, "conclusion": "skipped"},
        ]
        assert len(drop_superseded_non_verdicts(rows)) == 2

    def test_bare_caller_failure_is_never_dropped(self) -> None:
        """POSITIVE CONTROL: only non-verdict rows are dropped."""
        rows = [{**self.SKIPPED_CALLER, "conclusion": "failure"}, dict(self.REUSABLE)]
        assert len(drop_superseded_non_verdicts(rows)) == 2


class TestCancellationGraceFailsClosedOmn18355:
    """OMN-18355 — the bounded wait a cancelled external context earns.

    The live shape is replayed over real captured bytes in
    ``tests/ci/test_incident_replay_omn18355.py``. What is pinned HERE is the
    part a capture cannot show: every uncertain input still fails NOW. A grace
    window that swallowed a malformed timestamp, or that a caller could open by
    omitting an argument, would be a bypass wearing a fix's clothes.
    """

    NOW = datetime(2026, 9, 14, 0, 1, 32, tzinfo=UTC)

    def _cancelled(self, completed_at: str | None) -> JobState:
        return JobState(
            name="CodeQL",
            status="completed",
            conclusion="cancelled",
            run_attempt=1,
            completed_at=completed_at,
        )

    def test_a_fresh_cancellation_is_provisional(self) -> None:
        assert cancellation_is_provisional(
            self._cancelled("2026-09-14T00:01:03Z"), self.NOW
        )

    def test_no_clock_is_not_provisional(self) -> None:
        """A caller that forgets the time enforces the older, stricter rule."""
        assert not cancellation_is_provisional(
            self._cancelled("2026-09-14T00:01:03Z"), None
        )

    @pytest.mark.parametrize(
        "completed_at", [None, "", "not-a-timestamp", "2026-13-45"]
    )
    def test_an_unreadable_completion_time_is_not_provisional(
        self, completed_at: str | None
    ) -> None:
        assert not cancellation_is_provisional(self._cancelled(completed_at), self.NOW)

    def test_a_cancellation_past_the_grace_is_not_provisional(self) -> None:
        stale = self.NOW - timedelta(seconds=CANCELLED_SUPERSESSION_GRACE_S + 1)
        assert not cancellation_is_provisional(
            self._cancelled(stale.strftime("%Y-%m-%dT%H:%M:%SZ")), self.NOW
        )

    def test_a_wildly_future_completion_time_is_not_provisional(self) -> None:
        """A clock so wrong the row cannot be reasoned about fails, not waits."""
        skewed = self.NOW + timedelta(seconds=CANCELLED_SUPERSESSION_GRACE_S + 1)
        assert not cancellation_is_provisional(
            self._cancelled(skewed.strftime("%Y-%m-%dT%H:%M:%SZ")), self.NOW
        )

    @pytest.mark.parametrize(
        "conclusion", ["failure", "timed_out", "action_required", "skipped", "neutral"]
    )
    def test_only_a_cancellation_waits(self, conclusion: str) -> None:
        """No other conclusion earns the grace, whatever its timestamp."""
        state = JobState(
            name="CodeQL",
            status="completed",
            conclusion=conclusion,
            run_attempt=1,
            completed_at="2026-09-14T00:01:03Z",
        )
        assert not cancellation_is_provisional(state, self.NOW)

    def test_the_grace_is_one_declared_constant(self) -> None:
        """AC-4: the number lives once, in the module, beside its rationale."""
        source = (REPO_ROOT / "scripts" / "ci" / "ci_summary_gate.py").read_text(
            encoding="utf-8"
        )
        assert source.count("CANCELLED_SUPERSESSION_GRACE_S: int = 600") == 1
        # No second bare literal of the window anywhere in the checker: the
        # cap must be read from the constant, never re-typed at a use site.
        assert len(re.findall(r"(?<![\w.])600(?![\w.])", source)) == 1

    def test_the_non_verdict_vocabulary_excludes_cancelled(self) -> None:
        """Dropping a cancellation would let an older success green the head."""
        assert frozenset({"skipped", "neutral"}) == NON_VERDICT_CONCLUSIONS
        assert "cancelled" not in NON_VERDICT_CONCLUSIONS
        assert not (NON_VERDICT_CONCLUSIONS & EXTERNAL_GOOD_CONCLUSIONS)


# ---------------------------------------------------------------------------
# OMN-18960 (parent OMN-18943, epic OMN-18527) — layer 5, the default-deny
# external sweep.
# ---------------------------------------------------------------------------

SWEEP_FIXTURE = REPO_ROOT / "tests/ci/fixtures/omn18960_external_sweep_check_runs.json"


def _ci_summary_poll_step_text() -> str:
    """The `run:` body of the ci-summary job's poll step, read from ci.yml."""

    job = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]
    steps = [
        st for st in job["steps"] if "ci_summary_gate.py" in str(st.get("run") or "")
    ]
    assert len(steps) == 1, f"expected one poll step, found {len(steps)}"
    return str(steps[0]["run"])


def _sweep_fixture() -> dict[str, Any]:
    return json.loads(SWEEP_FIXTURE.read_text(encoding="utf-8"))


def _sweep_head(pr: str) -> dict[str, Any]:
    return _sweep_fixture()["pull_requests"][pr]


def _at_merge(head: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows a PRE-MERGE poller could have seen on that head.

    The filter lives here rather than in the fixture so it is readable in the
    assertion: a row that STARTED after the merge decision was written by a
    post-merge trigger and is structurally invisible to the gate.
    """

    merged = head["merged_at"]
    return [r for r in head["check_runs_all"] if (r.get("started_at") or "") <= merged]


def _row(
    name: str,
    conclusion: str | None = "success",
    *,
    status: str = "completed",
    run_id: int | None = None,
    completed_at: str | None = "2026-09-20T12:00:00Z",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": abs(hash(name)) % 10_000_000,
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "started_at": "2026-09-20T11:00:00Z",
        "completed_at": completed_at,
        "head_sha": "a" * 40,
    }
    if run_id is not None:
        row["html_url"] = (
            f"https://github.com/OmniNode-ai/omnibase_infra/actions/runs/{run_id}/job/1"
        )
    return row


NOW = datetime(2026, 9, 20, 23, 0, 0, tzinfo=UTC)


class TestExternalDefaultDenySweep:
    """AC-1 / AC-3 / AC-4 — a red nothing else names must fail the umbrella."""

    def test_red_unregistered_context_fails_and_the_same_set_green_passes(
        self,
    ) -> None:
        """THE red test. Today's behaviour is the first assertion's falsifier.

        Identical payloads apart from one conclusion, so the verdict flip is
        attributable to that row and to nothing else.
        """
        green_rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        red = green_rows + [_row("Some Unregistered Gate", "failure")]
        allgreen = green_rows + [_row("Some Unregistered Gate", "success")]

        code, report = evaluate(
            _all_gates("success"),
            check_runs=red,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert "Some Unregistered Gate (failure)" in report

        code, report = evaluate(
            _all_gates("success"),
            check_runs=allgreen,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report

    def test_the_pre_change_behaviour_is_reproducible_and_is_the_defect(self) -> None:
        """Waive the name in layer 5 and the red greens — the old fail-open.

        This is the control that proves the assertion above is about layer 5
        and not about some other part of the module having changed.
        """
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", "failure"))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions=_sweep_waiver("Some Unregistered Gate"),
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report

    @pytest.mark.parametrize(
        "conclusion",
        [
            "failure",
            "timed_out",
            "action_required",
            "startup_failure",
            "stale",
            "skipped",
            "neutral",
        ],
    )
    def test_the_bar_is_strict_and_only_success_passes(self, conclusion: str) -> None:
        """OMN-18979, operator ruling 2026-09-21, replacing OMN-18960's bar.

        `skipped`, `neutral` and `stale` now FAIL alongside the refusals. The
        earlier refusal-only set, shipped beside an EMPTY registry, tolerated
        exactly what a list would without writing any of it down. The by-design
        non-green names are named in EXTERNAL_SWEEP_EXCLUSIONS instead.
        """
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", conclusion))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert f"Some Unregistered Gate ({conclusion})" in report

    def test_only_success_is_in_the_good_set(self) -> None:
        assert frozenset({"success"}) == SWEEP_GOOD_CONCLUSIONS

    def test_a_success_row_passes(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", "success"))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report

    def test_a_skip_inside_the_rerun_window_is_pending_not_a_quiet_pass(
        self,
    ) -> None:
        """OMN-18991 changed this from SUCCESS to PENDING, deliberately.

        `skipped` is in this module's supersedable set, so a skip whose
        producer is demonstrably about to re-run is held rather than turned
        into a terminal refusal. It used to be held by passing QUIETLY, which
        is a hole: a replacement that never arrived was never re-examined. It
        is now PENDING, so the poller looks again, and the same row reds with
        a named reason once the grace closes.
        """
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(
            _row(
                "Some Unregistered Gate",
                "skipped",
                completed_at=(NOW - timedelta(seconds=30)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            )
        )
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_PENDING, report
        assert "awaiting an automatic replacement" in report

    def test_an_in_run_job_is_not_double_judged_by_layer_five(self) -> None:
        """A soft-allowlisted in-run job also appears as a check-run.

        Layer 3 admitted it deliberately; layer 5 must not overturn that from
        the other side of the same head.
        """
        allowlisted = sorted(SOFT_ALLOWLIST)[0]
        jobs = _all_gates("success") + [
            {"name": allowlisted, "status": "completed", "conclusion": "failure"}
        ]
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row(allowlisted, "failure"))
        code, report = evaluate(
            jobs,
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report
        assert allowlisted not in report.split("external default-deny sweep")[1]

    # -- AC-3, event scoping -------------------------------------------------

    def test_a_non_pull_request_event_row_is_not_swept(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Nightly Thing", "failure", run_id=777))
        runs = [{"id": 777, "event": "schedule", "name": "Nightly", "path": "x.yml"}]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            workflow_runs=runs,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report

    def test_a_pull_request_event_row_is_swept(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Nightly Thing", "failure", run_id=777))
        runs = [
            {"id": 777, "event": "pull_request", "name": "Nightly", "path": "x.yml"}
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            workflow_runs=runs,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report

    def test_an_unattributable_row_is_swept_not_exempted(self) -> None:
        """A GitHub App row carries no run URL, and an allow list would free it.

        Measured: 20 such rows in the window, all from the change-control
        writer, plus the code-scanning producer.
        """
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("App Written Gate", "failure"))  # no html_url at all
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            workflow_runs=[
                {"id": 1, "event": "pull_request", "name": "n", "path": "p"}
            ],
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert "App Written Gate (failure)" in report

    def test_a_row_whose_run_is_absent_from_the_index_is_swept(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Unlisted Run Gate", "failure", run_id=999))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            workflow_runs=[{"id": 1, "event": "schedule", "name": "n", "path": "p"}],
            now=NOW,
        )
        assert code == EXIT_FAILURE, report

    def test_omitting_the_workflow_runs_argument_enforces_rather_than_exempts(
        self,
    ) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Nightly Thing", "failure", run_id=777))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report

    def test_resolve_check_run_event_reads_both_url_fields_and_fails_open_to_none(
        self,
    ) -> None:
        events = check_run_event_index(
            [{"id": 42, "event": "push"}, {"id": 0, "event": "push"}, {"id": 43}]
        )
        assert events == {42: "push"}
        base = "https://github.com/OmniNode-ai/omnibase_infra/actions/runs/42/job/9"
        assert resolve_check_run_event({"html_url": base}, events) == "push"
        assert resolve_check_run_event({"details_url": base}, events) == "push"
        assert (
            resolve_check_run_event({"html_url": "https://example.test/"}, events)
            is None
        )
        assert resolve_check_run_event({}, events) is None

    # -- AC-4, the report ----------------------------------------------------

    def test_a_clean_sweep_records_what_it_looked_at(self) -> None:
        """Rule 16 — a sweep that finds nothing and says nothing is not evidence."""
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows += [_row("Advisory A"), _row("Advisory B")]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report
        assert "external default-deny sweep: 2 unregistered context(s) judged" in report


class TestSweepExclusionRegistryFileOmn22478:
    """The registry is the JSON file beside the gate; a malformed file fails closed."""

    def test_the_shipped_registry_is_the_json_file_beside_the_gate(self) -> None:
        from scripts.ci import ci_summary_gate as gate_module

        assert (
            gate_module.SWEEP_EXCLUSIONS_FILE.name == "ci_summary_sweep_exclusions.json"
        )
        assert gate_module.SWEEP_EXCLUSIONS_FILE.is_file()
        assert gate_module.load_sweep_exclusions(
            gate_module.SWEEP_EXCLUSIONS_FILE
        ) == dict(EXTERNAL_SWEEP_EXCLUSIONS)

    def test_control_a_malformed_registry_raises_instead_of_admitting_everything(
        self, tmp_path: Path
    ) -> None:
        from scripts.ci import ci_summary_gate as gate_module

        bad = tmp_path / "bad.json"
        bad.write_text('{"Tessl Reviewer": {"reason": "x"}}', encoding="utf-8")
        with pytest.raises(TypeError):
            gate_module.load_sweep_exclusions(bad)
        bad.write_text("not json", encoding="utf-8")
        with pytest.raises(ValueError):
            gate_module.load_sweep_exclusions(bad)


DELEGATION_HEALTH_CONTEXT = "delegation-health-check / Delegation Health Check"


def _run_gate_cli(
    tmp_path: Path, event_name: str, check_runs: list[dict[str, Any]]
) -> tuple[int, str]:
    """Run the gate the way the CI Summary poller does: main() over files."""
    import contextlib
    import io

    from scripts.ci import ci_summary_gate

    jobs = [
        _job(g, "success")
        for g in (*strict_gates_for_event(event_name), *SKIPPABLE_GATE_JOBS)
    ]
    (tmp_path / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    (tmp_path / "check_runs.json").write_text(
        json.dumps({"check_runs": check_runs}), encoding="utf-8"
    )

    class _Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Self:
            return cls(2026, 11, 18, 12, 0, tzinfo=UTC)

    out = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(out):
        mp.setattr(ci_summary_gate, "datetime", _Clock)
        code = ci_summary_gate.main(
            [
                "--jobs-file",
                str(tmp_path / "jobs.json"),
                "--check-runs-file",
                str(tmp_path / "check_runs.json"),
                "--event-name",
                event_name,
                "--base-ref",
                "dev",
            ]
        )
    return code, out.getvalue()


class TestDelegationHealthCheckLeavesRequiredListsOmn25514:
    """OMN-25514 (plan step S1): no PR head waits on the delegation signal."""

    @staticmethod
    def _required_rows() -> list[dict[str, Any]]:
        return [
            _row(c, completed_at="2026-11-18T11:00:00Z")
            for c in EXPECTED_EXTERNAL_CONTEXTS
            if c != DELEGATION_HEALTH_CONTEXT
        ]

    def test_a_pull_request_head_without_the_row_reads_green(
        self, tmp_path: Path
    ) -> None:
        code, report = _run_gate_cli(tmp_path, "pull_request", self._required_rows())
        assert code == EXIT_SUCCESS, report
        assert DELEGATION_HEALTH_CONTEXT not in report

    def test_a_merge_group_head_without_the_row_reads_green(
        self, tmp_path: Path
    ) -> None:
        code, report = _run_gate_cli(tmp_path, "merge_group", self._required_rows())
        assert code == EXIT_SUCCESS, report
        assert DELEGATION_HEALTH_CONTEXT not in report

    def test_a_pull_request_head_with_a_red_row_fails_once_the_exclusion_expired(
        self, tmp_path: Path
    ) -> None:
        rows = [
            *self._required_rows(),
            _row(
                DELEGATION_HEALTH_CONTEXT,
                "failure",
                completed_at="2026-11-18T11:00:00Z",
            ),
        ]
        code, report = _run_gate_cli(tmp_path, "pull_request", rows)
        assert code == EXIT_FAILURE, report
        assert DELEGATION_HEALTH_CONTEXT in report

    def test_control_another_red_external_row_still_fails(self, tmp_path: Path) -> None:
        """Positive control: the exclusion admits exactly its own name."""
        rows = [
            *self._required_rows(),
            _row("Some Other Check", "failure", completed_at="2026-11-18T11:00:00Z"),
        ]
        code, report = _run_gate_cli(tmp_path, "pull_request", rows)
        assert code == EXIT_FAILURE, report
        assert "Some Other Check" in report


class TestExternalSweepExclusions:
    """AC-2 — the exclusion registry is closed-ended or it is an allowlist."""

    def test_the_registry_holds_exactly_the_measured_names(self) -> None:
        """Under the strict bar, every by-design non-green name needs an entry.

        OMN-18960 shipped this empty beside a weaker conclusion set, which the
        2026-09-21 ruling identified as a hidden allowlist. Retired OCC names
        have been removed; the remaining measured names and the path-filtered
        OMN-19218 entry still carry a reviewed tolerance.
        """
        assert set(EXTERNAL_SWEEP_EXCLUSIONS) == {
            "verify",
            "Docker Integration Tests",
            "Security Scan (Trivy)",
            "Image Size Analysis",
            "Hostile Reviewer (adversarial gate)",
            "Hostile Review Gate",
            "Hostile Review Thread Gate",
            "Hostile Review Judge",
            "Enforce clean + promoted build source",
        }

    def test_every_entry_carries_a_reason_an_owner_and_both_dates(self) -> None:
        renewed = "2026-12-19"
        # OMN-22478, operator RULING 2026-11-05T20:27:56Z: the automated review.
        review = {n for n in EXTERNAL_SWEEP_EXCLUSIONS if "Hostile Review" in n}
        for name, entry in EXTERNAL_SWEEP_EXCLUSIONS.items():
            if name in review:
                assert entry.ticket == "OMN-22478", name
                assert (entry.added, entry.expires) == ("2026-11-05", "2027-02-03")
                continue
            assert entry.reason.strip(), name
            assert entry.ticket.startswith("OMN-"), name
            assert entry.added == renewed, name
            assert entry.expires == "2027-03-19", name

    def test_the_delegation_health_check_is_neither_registered_nor_excluded(
        self,
    ) -> None:
        """OMN-25514: the dated exclusion expired 2026-12-17 and was deleted."""
        assert DELEGATION_HEALTH_CONTEXT not in EXPECTED_EXTERNAL_CONTEXTS
        assert DELEGATION_HEALTH_CONTEXT not in EXTERNAL_SWEEP_EXCLUSIONS

    def test_no_entry_overlaps_the_registered_tuple(self) -> None:
        """A name in both would be judged by layer 4 and never reach layer 5."""
        assert not set(EXTERNAL_SWEEP_EXCLUSIONS) & set(EXPECTED_EXTERNAL_CONTEXTS)

    def test_every_shipped_entry_is_wellformed(self) -> None:
        assert validate_sweep_exclusions(EXTERNAL_SWEEP_EXCLUSIONS) == []

    def test_no_shipped_entry_has_expired(self) -> None:
        """The calendar tripwire.

        An expiry reaches a person through THIS red test rather than through a
        wedged pull request, because `active_sweep_exclusions` drops an expired
        entry silently and re-arms the gate. This assertion stops the registry
        becoming open-ended.
        """
        _active, expired = active_sweep_exclusions(
            EXTERNAL_SWEEP_EXCLUSIONS, now=datetime.now(UTC)
        )
        assert expired == (), (
            "expired sweep exclusion(s) "
            f"{expired}: re-argue the entry with fresh numbers and a new date, "
            "or delete it and let the sweep judge the name again"
        )

    def test_no_shipped_entry_expires_on_2026_12_20(self) -> None:
        """OMN-23415: the five 2026-09 entries were renewed with fresh numbers.

        Fixed clock, so it is RED on the unrenewed registry today and stays
        deterministic after the date passes.
        """
        _active, expired = active_sweep_exclusions(
            EXTERNAL_SWEEP_EXCLUSIONS, now=datetime(2026, 12, 20, tzinfo=UTC)
        )
        assert expired == ()

    @pytest.mark.parametrize(
        ("entry", "fragment"),
        [
            (
                SweepExclusion("", "OMN-1", "2026-09-20", "2026-10-20"),
                "reason is empty",
            ),
            (
                SweepExclusion("r", "see the ticket", "2026-09-20", "2026-10-20"),
                "is not an OMN-<number> reference",
            ),
            (SweepExclusion("r", "OMN-1", "soon", "2026-10-20"), "added 'soon'"),
            (SweepExclusion("r", "OMN-1", "2026-09-20", ""), "expires ''"),
            (
                SweepExclusion("r", "OMN-1", "2026-09-20", "2026-09-20"),
                "is not after added",
            ),
            (
                SweepExclusion("r", "OMN-1", "2026-09-20", "2027-09-20"),
                f"exceeds the {SWEEP_EXCLUSION_MAX_DAYS}d cap",
            ),
        ],
    )
    def test_a_malformed_entry_is_refused(
        self, entry: SweepExclusion, fragment: str
    ) -> None:
        findings = validate_sweep_exclusions({"X": entry})
        assert findings, "a malformed entry must produce a finding"
        assert any(fragment in f for f in findings), findings

    def test_a_malformed_entry_fails_the_gate_rather_than_warning(self) -> None:
        """An unreviewable exception is worse than none: it reads as considered."""
        code, report = evaluate(
            _all_gates("success"),
            check_runs=[_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS],
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions={"X": SweepExclusion("", "nope", "x", "y")},
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert "external sweep exclusion registry REFUSED" in report

    def test_an_expired_entry_stops_excluding_and_says_so(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", "failure"))
        expired = {
            "Some Unregistered Gate": SweepExclusion(
                reason="owned elsewhere",
                ticket="OMN-18960",
                added="2026-08-01",
                expires="2026-09-01",
            )
        }
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions=expired,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert "EXPIRED (no longer excluding): Some Unregistered Gate" in report

    def test_a_missing_clock_admits_nothing(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", "failure"))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions=_sweep_waiver("Some Unregistered Gate"),
        )
        assert code == EXIT_FAILURE, report

    def test_an_applied_exclusion_is_named_in_the_report(self) -> None:
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(_row("Some Unregistered Gate", "failure"))
        _code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions=_sweep_waiver("Some Unregistered Gate"),
            now=NOW,
        )
        assert "exclusions applied: Some Unregistered Gate" in report

    def test_every_applied_exclusion_is_named_not_just_the_first(self) -> None:
        """OMN-18960 AC-4, the 'every excluded name' half.

        Three excluded rows are on the head, so a report that named only the
        first (or only one of several) fails this. Two more rows are judged and
        green, so the population line must read 2 and must not count the
        excluded rows. A registry entry whose name is absent from the head is
        not an applied exclusion and must not be named.
        """
        excluded_names = ("Zeta Excluded Gate", "Alpha Excluded Gate", "Mid Excluded")
        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows += [_row("Judged One"), _row("Judged Two")]
        rows += [_row(n, "failure") for n in excluded_names]
        waivers: dict[str, SweepExclusion] = {}
        for n in (*excluded_names, "Not On This Head"):
            waivers.update(_sweep_waiver(n))
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            sweep_exclusions=waivers,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report
        assert (
            "external sweep exclusions applied: "
            "Alpha Excluded Gate, Mid Excluded, Zeta Excluded Gate"
        ) in report
        assert "Not On This Head" not in report
        assert "external default-deny sweep: 2 unregistered context(s) judged" in report


class TestExternalSweepAgainstRealHeads:
    """AC-5 — proven on the real pre-change tree, with the counts recorded."""

    PRS = ("3894", "3893", "3892")
    # Judge terminal refusals after the captured rows' supersession grace.
    OBSERVED_AT = NOW + timedelta(days=1)

    def test_the_fixture_is_the_real_unfiltered_head_state(self) -> None:
        """Positive control for the fixture itself before anything is read off it."""
        fixture = _sweep_fixture()
        assert set(fixture["pull_requests"]) == set(self.PRS)
        for pr in self.PRS:
            head = _sweep_head(pr)
            assert len(head["check_runs_all"]) > 100, pr
            assert len(head["workflow_runs"]) > 40, pr
            assert len(head["in_run_job_names"]) > 40, pr
            assert len(head["head_sha"]) == 40

    @pytest.mark.parametrize("pr", PRS)
    def test_merge_time_state_sweeps_retired_occ_rows_and_really_looked(
        self, pr: str
    ) -> None:
        """Recorded OCC non-verdicts now fail without their retired exclusions.

        Keep the capture unchanged and observe it after the supersession grace,
        while the live exclusions remain unexpired. Assert the stricter verdict
        alongside the population count. No other recorded row should fail.
        """
        head = _sweep_head(pr)
        failures, _in_flight, swept, _excluded, _prov = evaluate_external_sweep(
            _at_merge(head),
            expected=EXPECTED_EXTERNAL_CONTEXTS,
            in_run_names=frozenset(head["in_run_job_names"]),
            self_name="CI Summary",
            exclusions=EXTERNAL_SWEEP_EXCLUSIONS,
            events=check_run_event_index(head["workflow_runs"]),
            now=self.OBSERVED_AT,
        )
        expected_failures = [
            f"{name} ({row['conclusion']})"
            for name, row in sorted(latest_check_run_rows(_at_merge(head)).items())
            if name.startswith(("occ-autobind", "occ-companion-effect"))
            and row["conclusion"] != "success"
            and resolve_check_run_event(
                row, check_run_event_index(head["workflow_runs"])
            )
            not in SWEEP_NON_PR_EVENTS
        ]
        assert expected_failures
        assert failures == expected_failures, failures
        assert len(swept) >= 30, (pr, len(swept))

    @pytest.mark.parametrize("pr", PRS)
    def test_registry_excludes_live_rows_on_every_real_head(self, pr: str) -> None:
        """Removing the live exclusions adds their rows to the swept population.

        Historical OCC rows fail either way. The remaining registry still acts
        on live subjects, even where the captured excluded row was successful.
        """
        head = _sweep_head(pr)
        failures, _in_flight, _swept, _excluded, _prov = evaluate_external_sweep(
            _at_merge(head),
            expected=EXPECTED_EXTERNAL_CONTEXTS,
            in_run_names=frozenset(head["in_run_job_names"]),
            self_name="CI Summary",
            exclusions={},
            events=check_run_event_index(head["workflow_runs"]),
            now=self.OBSERVED_AT,
        )
        with_registry, _, with_swept, excluded, _ = evaluate_external_sweep(
            _at_merge(head),
            expected=EXPECTED_EXTERNAL_CONTEXTS,
            in_run_names=frozenset(head["in_run_job_names"]),
            self_name="CI Summary",
            exclusions=EXTERNAL_SWEEP_EXCLUSIONS,
            events=check_run_event_index(head["workflow_runs"]),
            now=self.OBSERVED_AT,
        )
        assert excluded
        assert set(_swept) - set(with_swept) == set(excluded)
        assert set(failures) >= set(with_registry)

    @pytest.mark.parametrize("pr", PRS)
    def test_post_merge_state_carries_reds_the_merge_time_state_does_not(
        self, pr: str
    ) -> None:
        """Post-merge rows add real refusals beyond the historical OCC rows.

        The full post-merge row set for these same heads carries genuinely red
        rows from `runtime-rebuild-trigger.yml` jobs gated on
        `github.event.pull_request.merged == true`. They prove the sweep
        detects a red when one is present, and they are ALSO the reason the
        merge-time slice is the honest population: a pre-merge poller cannot
        see a row that does not exist yet.
        """
        head = _sweep_head(pr)
        failures, _in_flight, _swept, _excluded, _prov = evaluate_external_sweep(
            head["check_runs_all"],
            expected=EXPECTED_EXTERNAL_CONTEXTS,
            in_run_names=frozenset(head["in_run_job_names"]),
            self_name="CI Summary",
            exclusions=EXTERNAL_SWEEP_EXCLUSIONS,
            events=check_run_event_index(head["workflow_runs"]),
            now=self.OBSERVED_AT,
        )
        assert failures, "the positive control found no red — the sweep is vacuous"
        assert any("Verify dev lane applied the redeploy" in f for f in failures), (
            failures
        )

    def test_the_lineage_enforce_job_skipped_on_a_pull_request_is_not_red(
        self,
    ) -> None:
        """OMN-19218 AC1, on a real clean head plus the one row it lacked.

        `prod-promotion-lineage.yml` runs on pull_request for paths that include
        the deploy-agent executor, and its `Enforce clean + promoted build
        source` job is gated on `workflow_call`, so on such a PR it is always
        `skipped`. None of the measured heads touched those paths. The row is
        cloned from a real pull-request row on the same head so its event
        attribution is the real one; only the name, id and conclusion change.
        """
        head = _sweep_head("3894")
        rows = _at_merge(head)
        name = "Enforce clean + promoted build source"
        assert all(r["name"] != name for r in rows)
        template = next(r for r in rows if r["name"] == "Handler Contract Compliance")
        skipped = {**template, "name": name, "id": -19218, "conclusion": "skipped"}

        def _run(exclusions: dict[str, SweepExclusion]) -> list[str]:
            failures, _f, _s, _e, _p = evaluate_external_sweep(
                [*rows, skipped],
                expected=EXPECTED_EXTERNAL_CONTEXTS,
                in_run_names=frozenset(head["in_run_job_names"]),
                self_name="CI Summary",
                exclusions=exclusions,
                events=check_run_event_index(head["workflow_runs"]),
                now=self.OBSERVED_AT,
            )
            return failures

        pre_fix = {k: v for k, v in EXTERNAL_SWEEP_EXCLUSIONS.items() if k != name}
        with_registry = _run(EXTERNAL_SWEEP_EXCLUSIONS)
        assert f"{name} (skipped)" not in with_registry
        assert _run(pre_fix) == sorted([*with_registry, f"{name} (skipped)"])

    def test_flipping_one_real_row_flips_the_verdict(self) -> None:
        """Flipping one real row adds exactly its refusal, then restores it."""
        head = _sweep_head("3894")
        rows = _at_merge(head)
        target = "Handler Contract Compliance"
        assert any(r["name"] == target for r in rows)

        def _run(payload: list[dict[str, Any]]) -> list[str]:
            failures, _f, _s, _e, _p = evaluate_external_sweep(
                payload,
                expected=EXPECTED_EXTERNAL_CONTEXTS,
                in_run_names=frozenset(head["in_run_job_names"]),
                self_name="CI Summary",
                exclusions=EXTERNAL_SWEEP_EXCLUSIONS,
                events=check_run_event_index(head["workflow_runs"]),
                now=self.OBSERVED_AT,
            )
            return failures

        original_failures = _run(rows)
        assert not any(f.startswith(f"{target} (") for f in original_failures)
        flipped = [
            {**r, "conclusion": "failure"} if r["name"] == target else r for r in rows
        ]
        assert _run(flipped) == sorted([*original_failures, f"{target} (failure)"])
        assert _run(rows) == original_failures

    def test_the_real_head_exercises_every_attribution_branch(self) -> None:
        """The event index is not decoration: real heads hit all three arms."""
        head = _sweep_head("3894")
        events = check_run_event_index(head["workflow_runs"])
        resolved = [
            resolve_check_run_event(r, events)
            for r in latest_check_run_rows(head["check_runs_all"]).values()
        ]
        assert "pull_request" in resolved
        assert None in resolved, (
            "no unattributable row — the fail-closed arm is untested"
        )
        assert len(events) > 40


class TestTheSweepIsWiredIntoTheProductionPoller:
    """The module can be perfect and the gate still ship inert.

    ``tests/ci/test_gate_cli_passes_a_clock_omn17864.py`` records the incident
    this guards against in full: a sibling port changed the gate module and not
    that repository's poller, every unit test passed, strict type checking
    passed, and the gate shipped COMPLETELY INERT. Layer 5 has the same shape —
    with no ``--workflow-runs-file`` the sweep still runs, but its event
    scoping resolves nothing, and with no CI change at all nothing would have
    told anyone. These two assertions are the wiring.
    """

    def test_main_forwards_the_workflow_runs_file_to_evaluate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scripts.ci import ci_summary_gate

        captured: dict[str, Any] = {}

        def _fake_evaluate(_jobs: object, **kwargs: object) -> tuple[int, str]:
            captured.update(kwargs)
            return ci_summary_gate.EXIT_PENDING, "stubbed"

        monkeypatch.setattr(ci_summary_gate, "evaluate", _fake_evaluate)
        (tmp_path / "jobs.json").write_text("[]", encoding="utf-8")
        (tmp_path / "check_runs.json").write_text(
            '{"check_runs": []}', encoding="utf-8"
        )
        (tmp_path / "workflow_runs.json").write_text(
            '{"workflow_runs": [{"id": 7, "event": "push"}]}', encoding="utf-8"
        )
        ci_summary_gate.main(
            [
                "--jobs-file",
                str(tmp_path / "jobs.json"),
                "--check-runs-file",
                str(tmp_path / "check_runs.json"),
                "--workflow-runs-file",
                str(tmp_path / "workflow_runs.json"),
            ]
        )
        assert captured["workflow_runs"] == [{"id": 7, "event": "push"}]
        assert "pr_context" not in captured
        assert "conditional_sweep_exclusions" not in captured

    def test_an_unreadable_workflow_runs_file_sweeps_rather_than_exempts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scripts.ci import ci_summary_gate

        captured: dict[str, Any] = {}

        def _fake_evaluate(_jobs: object, **kwargs: object) -> tuple[int, str]:
            captured.update(kwargs)
            return ci_summary_gate.EXIT_PENDING, "stubbed"

        monkeypatch.setattr(ci_summary_gate, "evaluate", _fake_evaluate)
        (tmp_path / "jobs.json").write_text("[]", encoding="utf-8")
        ci_summary_gate.main(
            [
                "--jobs-file",
                str(tmp_path / "jobs.json"),
                "--workflow-runs-file",
                str(tmp_path / "does-not-exist.json"),
            ]
        )
        assert captured["workflow_runs"] is None

    def test_the_poller_fetches_the_runs_and_passes_the_flag(self) -> None:
        """Read off ci.yml itself, so a module-only change is a RED test."""

        step = _ci_summary_poll_step_text()
        assert "actions/runs?head_sha=${HEAD_SHA}&per_page=100" in step, (
            "the poller does not fetch the workflow runs, so layer 5 resolves "
            "no events and every row is swept blind"
        )
        assert "--workflow-runs-file workflow_runs.json" in step, (
            "the poller does not pass the workflow-runs file to the gate"
        )
        assert "rm -f check_runs.json workflow_runs.json" in step, (
            "a stale workflow_runs.json from an earlier poll would attribute "
            "rows against the wrong index"
        )
        for flag in ("--pr-title", "--pr-head-ref", "--event-actor"):
            assert flag not in step
        poll_step = next(
            step
            for step in _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]["steps"]
            if "ci_summary_gate.py" in str(step.get("run", ""))
        )
        assert not {"PR_TITLE", "PR_HEAD_REF", "EVENT_ACTOR"} & set(poll_step["env"])


class TestSupersededCancellationOrdering:
    """OMN-18979: a cancelled superseded attempt must not outrank its replacement.

    Raised against the merged sweep: a superseding attempt cancels a job, the
    head then carries both a cancelled row and a successful one for the same
    context name, and the sweep reported the cancelled one on a pull request
    whose tests had all passed. A rerun cleared it.

    MEASURED BEFORE CHANGING ANYTHING, because the two directions named in the
    report already behaved correctly. Across 5 recent heads carrying 8 names
    with BOTH a cancelled and a successful row, latest-wins picked the
    cancelled row ZERO times. The reachable hazard is narrower and is the
    third case below: `started_at` is second-granular, so a cancellation
    written in the same second as its replacement fell through to the
    check-run id, which orders by CREATION and can put the cancellation last.
    """

    @staticmethod
    def _pair(
        first: tuple[int, str, str, str], second: tuple[int, str, str, str]
    ) -> list[dict[str, Any]]:
        return [
            {
                "id": i,
                "name": "Gate X",
                "status": "completed",
                "conclusion": c,
                "started_at": s,
                "completed_at": e,
                "head_sha": "a" * 40,
            }
            for (i, c, s, e) in (first, second)
        ]

    def _sweep(self, rows: list[dict[str, Any]]) -> list[str]:
        failures, _f, _s, _e, _p = evaluate_external_sweep(
            rows,
            expected=(),
            in_run_names=frozenset(),
            self_name="CI Summary",
            exclusions={},
            events={},
            now=NOW,
        )
        return failures

    def test_cancelled_then_succeeded_reads_green(self) -> None:
        """The replacement is the verdict about the head."""
        rows = self._pair(
            (1, "cancelled", "2026-09-20T10:00:00Z", "2026-09-20T10:01:00Z"),
            (2, "success", "2026-09-20T10:05:00Z", "2026-09-20T10:09:00Z"),
        )
        assert latest_check_run_rows(rows)["Gate X"]["conclusion"] == "success"
        assert self._sweep(rows) == []

    def test_succeeded_then_cancelled_still_reads_red(self) -> None:
        """The other direction must NOT be relaxed.

        A cancellation that genuinely comes last is the newest thing known
        about the head, and treating it as green because an older success
        exists is the stale-green this module must never manufacture.
        """
        rows = self._pair(
            (1, "success", "2026-09-20T10:00:00Z", "2026-09-20T10:01:00Z"),
            (2, "cancelled", "2026-09-20T10:05:00Z", "2026-09-20T10:09:00Z"),
        )
        assert latest_check_run_rows(rows)["Gate X"]["conclusion"] == "cancelled"
        failures = self._sweep(rows)
        assert len(failures) == 1, failures
        # OMN-18991: a settled cancellation reports its own reason token and
        # names the remedy, because a re-run clears it and a code change does
        # not. A reader who cannot tell those apart hunts a defect that is
        # not in the diff.
        assert failures[0].startswith("Gate X (cancelled_without_replacement:")
        assert "re-running the producer clears it" in failures[0]

    def test_a_same_second_pair_is_ordered_by_completion_not_by_id(self) -> None:
        """THE case the refinement fixes, and the red test for it.

        Both rows share a `started_at`, and the cancellation carries the
        HIGHER check-run id because ids order by creation. Under the previous
        tie-break the cancellation won and the sweep reddened a head whose
        replacement had already succeeded.
        """
        rows = self._pair(
            (9, "cancelled", "2026-09-20T10:00:00Z", "2026-09-20T10:01:00Z"),
            (2, "success", "2026-09-20T10:00:00Z", "2026-09-20T10:02:00Z"),
        )
        assert latest_check_run_rows(rows)["Gate X"]["conclusion"] == "success"
        assert self._sweep(rows) == []

    def test_a_same_second_pair_still_reds_when_the_cancellation_completed_last(
        self,
    ) -> None:
        """The mirror of the case above, so the refinement is not a blanket pass."""
        rows = self._pair(
            (9, "success", "2026-09-20T10:00:00Z", "2026-09-20T10:01:00Z"),
            (2, "cancelled", "2026-09-20T10:00:00Z", "2026-09-20T10:02:00Z"),
        )
        assert latest_check_run_rows(rows)["Gate X"]["conclusion"] == "cancelled"
        failures = self._sweep(rows)
        assert len(failures) == 1, failures
        # OMN-18991: a settled cancellation reports its own reason token and
        # names the remedy, because a re-run clears it and a code change does
        # not. A reader who cannot tell those apart hunts a defect that is
        # not in the diff.
        assert failures[0].startswith("Gate X (cancelled_without_replacement:")
        assert "re-running the producer clears it" in failures[0]

    def test_the_refinement_changes_nothing_when_started_at_differs(self) -> None:
        """Every case measured on this repository has distinct start times.

        Pinning that keeps the change a refinement: a later id can still break
        a full tie, and the ordering on distinct start times is untouched.
        """
        rows = self._pair(
            (99, "failure", "2026-09-20T10:00:00Z", "2026-09-20T10:30:00Z"),
            (1, "success", "2026-09-20T10:05:00Z", "2026-09-20T10:06:00Z"),
        )
        assert latest_check_run_rows(rows)["Gate X"]["conclusion"] == "success"


class TestLoneCancellationOnBothSidesOfTheGrace:
    """OMN-18991, the ruling's case, and the one the field report actually hit.

    MEASURED on omnibase_infra#3913, head 236f36698. Three gate contexts were
    cancelled at 10:39:56Z by a superseding attempt. The poller's final
    verdict landed at 10:50:36Z, forty seconds after the grace closed, and it
    failed on those cancellations. The successful replacements started at
    10:53:42Z, THREE MINUTES after the poller gave up. Reading that head now
    shows six rows and resolves green under both the old ordering key and the
    new one, which is why the report read as a collapse bug and was not one:
    at verdict time there was ONE row per name and it was the cancellation.

    The replacement took 13 minutes 45 seconds against a grace of ten. That
    gap is reported as a measurement, not silently widened.

    The ruling: inside the grace a lone cancellation is PENDING; outside it
    reds, under a reason that names the remedy so the reader knows a re-run
    clears it rather than a code change.
    """

    @staticmethod
    def _lone_cancellation(age_s: int) -> list[dict[str, Any]]:
        """One cancelled row and NO replacement, aged `age_s` seconds."""

        rows = [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]
        rows.append(
            _row(
                "Superseded Gate",
                "cancelled",
                completed_at=(NOW - timedelta(seconds=age_s)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            )
        )
        return rows

    def test_inside_the_grace_it_is_pending_and_not_a_pass(self) -> None:
        """A replacement is demonstrably due, so the poller looks again.

        PENDING rather than SUCCESS matters: passing quietly would let a
        cancellation that is never replaced through on the next poll's
        silence, which is the hole this closes.
        """
        code, report = evaluate(
            _all_gates("success"),
            check_runs=self._lone_cancellation(CANCELLED_SUPERSESSION_GRACE_S - 60),
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_PENDING, report
        assert "Superseded Gate" in report
        assert "awaiting an automatic replacement" in report

    def test_outside_the_grace_it_reds_under_its_own_named_reason(self) -> None:
        """And the reason says what to do, not only what happened."""
        code, report = evaluate(
            _all_gates("success"),
            check_runs=self._lone_cancellation(CANCELLED_SUPERSESSION_GRACE_S + 60),
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_FAILURE, report
        assert "cancelled_without_replacement" in report
        assert "no replacement row" in report
        assert "re-running the producer clears it" in report

    def test_the_reason_is_distinct_from_an_ordinary_refusal(self) -> None:
        """A producer saying no and a replacement never arriving are not the same.

        Reporting both as `(cancelled)` sent a reader looking for a defect in
        a diff that had none, which is what happened on #3913.
        """
        _c, ordinary = evaluate(
            _all_gates("success"),
            check_runs=[
                *[_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS],
                _row("Superseded Gate", "failure"),
            ],
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert "Superseded Gate (failure)" in ordinary
        assert "cancelled_without_replacement" not in ordinary

    def test_a_replacement_on_the_same_head_clears_it_without_a_grace(self) -> None:
        """The #3913 head as it reads NOW: the cancellation is not lone.

        Once the replacement exists, resolution picks it and the age of the
        cancellation stops mattering at all. This is the control that keeps
        the two mechanisms apart: ordering handles a replaced cancellation,
        the grace handles an unreplaced one.
        """
        rows = self._lone_cancellation(CANCELLED_SUPERSESSION_GRACE_S + 3600)
        rows.append(
            _row(
                "Superseded Gate",
                "success",
                completed_at=(NOW - timedelta(seconds=10)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            )
        )
        # the replacement started later, as it does on a real re-run
        rows[-1]["started_at"] = "2026-09-20T23:00:00Z"
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report
        assert "cancelled_without_replacement" not in report


# ---------------------------------------------------------------------------
# OMN-19928: the bus ACL boundary job is a strict gate
# ---------------------------------------------------------------------------
BUS_ACL_BOUNDARY_GATE = "Bus ACL Boundary (OMN-19928)"


class TestBusAclBoundaryGateOmn19928:
    """Absent, skipped, cancelled and timed out each fail ``CI Summary``.

    ``CI Summary`` counts ``skipped`` as passed for a job it does not register,
    so a boundary job that is skipped, or deleted from ci.yml, would read green
    unless it is a strict gate. Each row goes through the real evaluator.
    """

    def _without_gate(self) -> list[dict[str, object]]:
        return [j for j in _all_gates("success") if j["name"] != BUS_ACL_BOUNDARY_GATE]

    def test_registered_as_strict(self) -> None:
        assert BUS_ACL_BOUNDARY_GATE in STRICT_GATE_JOBS

    def test_success_passes(self) -> None:
        code, _ = evaluate(_all_gates("success"))
        assert code == EXIT_SUCCESS

    @pytest.mark.parametrize(
        "conclusion", ["skipped", "cancelled", "timed_out", "failure"]
    )
    def test_non_success_conclusion_fails(self, conclusion: str) -> None:
        jobs = self._without_gate() + [_job(BUS_ACL_BOUNDARY_GATE, conclusion)]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, (conclusion, report)
        assert BUS_ACL_BOUNDARY_GATE in report

    def test_absent_is_never_success(self) -> None:
        # Absent is PENDING, which the poller converts to FAILURE at its
        # deadline; what it must never be is a vacuous SUCCESS.
        code, report = evaluate(self._without_gate())
        assert code == EXIT_PENDING
        assert BUS_ACL_BOUNDARY_GATE in report

    def test_job_is_unconditional_and_runs_the_boundary_suite(self) -> None:
        job = _load_workflow(CI_WORKFLOW)["jobs"]["bus-acl-boundary"]
        assert job["name"] == BUS_ACL_BOUNDARY_GATE
        assert job["if"] == DRAFT_IF
        assert "needs" not in job
        run_steps = " ".join(str(step.get("run", "")) for step in job["steps"])
        assert "tests/integration/bus_acl_boundary/" in run_steps
        env = next(
            step["env"]
            for step in job["steps"]
            if "bus_acl_boundary" in str(step.get("run", ""))
        )
        assert env["OMN18012_REQUIRE_HARNESS"] == "1"
        # It must never adopt a declared broker: no OMN18012_BROKER_* is passed.
        assert not any(key.startswith("OMN18012_BROKER_") for key in env)


# OMN-20077 -- the exact shape of the check-run that CI Summary let through on
# omnibase_infra#4274 (head 4d61341048f70a3a890c3bac6e7087f253cf5936, merged
# 2026-09-29T07:47:45Z). GitHub reported status in_progress AND conclusion
# failure on the same row; the gate read the status and never the conclusion.
INTEGRATION_TEST_COVERAGE_4274: dict[str, Any] = {
    "id": 109295007859,
    "name": "Integration Test Coverage",
    "status": "in_progress",
    "conclusion": "failure",
    "started_at": "2026-09-29T07:03:18Z",
    "completed_at": "2026-09-29T07:03:27Z",
    "head_sha": "4d61341048f70a3a890c3bac6e7087f253cf5936",
    "app": {"slug": "github-actions"},
}
# The poll that concluded SUCCESS on that head, 22 minutes after the row's
# completed_at, which is past the 1200 s failure grace.
NOW_4274 = datetime(2026, 9, 29, 7, 25, 58, tzinfo=UTC)
RUNNING_FAILURE_CONCLUSIONS = (
    "failure",
    "timed_out",
    "action_required",
    "startup_failure",
    "stale",
)


class TestRunningRowWithFailureConclusionOmn20077:
    """A row carrying a failure conclusion is red whatever its status says."""

    @staticmethod
    def _green_rows() -> list[dict[str, Any]]:
        return [_row(c) for c in HISTORICAL_EXTERNAL_CONTEXTS]

    def test_running_failure_row_from_4274_reds_the_layer5_sweep(self) -> None:
        """The defect itself: SUCCESS on origin/dev, FAILURE after the fix."""
        rows = [*self._green_rows(), INTEGRATION_TEST_COVERAGE_4274]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW_4274,
        )
        assert code == EXIT_FAILURE, report
        assert "Integration Test Coverage (failure" in report

    @pytest.mark.parametrize("conclusion", RUNNING_FAILURE_CONCLUSIONS)
    def test_running_failure_row_every_failure_class_conclusion_reds(
        self, conclusion: str
    ) -> None:
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", conclusion, status="in_progress"),
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_FAILURE, (conclusion, report)

    def test_running_failure_row_with_no_conclusion_stays_in_flight(self) -> None:
        """Unchanged: a running row with no verdict is reported, not waited on."""
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", None, status="in_progress"),
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, report
        assert "still running" in report

    @pytest.mark.parametrize("conclusion", ["success", "skipped", "neutral"])
    def test_running_failure_row_a_running_good_conclusion_never_passes_or_reds(
        self, conclusion: str
    ) -> None:
        """A running row with a non-failure conclusion is not a verdict either way."""
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", conclusion, status="in_progress"),
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_SUCCESS, (conclusion, report)
        assert "Some Unregistered Gate" in report
        assert "still running" in report

    def test_running_failure_row_inside_the_failure_grace_is_pending(self) -> None:
        """The OMN-17864 grace applies to a running failure row exactly as to a completed one."""
        fresh = (NOW - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", "failure", status="in_progress")
            | {"completed_at": fresh},
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_PENDING, report

    def test_running_failure_row_completed_failure_inside_the_grace_is_unchanged(
        self,
    ) -> None:
        fresh = (NOW - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", "failure") | {"completed_at": fresh},
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_PENDING, report

    def test_running_failure_row_cancelled_inside_the_cancellation_grace_is_pending(
        self,
    ) -> None:
        fresh = (NOW - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = [
            *self._green_rows(),
            _row("Some Unregistered Gate", "cancelled", status="in_progress")
            | {"completed_at": fresh},
        ]
        code, report = evaluate(
            _all_gates("success"),
            check_runs=rows,
            external_contexts=HISTORICAL_EXTERNAL_CONTEXTS,
            now=NOW,
        )
        assert code == EXIT_PENDING, report

    def test_running_failure_row_expected_external_context_reds_instead_of_waiting(
        self,
    ) -> None:
        """Layer 4: an asserted context with a running failure row is a failure."""
        context = HISTORICAL_EXTERNAL_CONTEXTS[0]
        failures, unresolved = evaluate_external_contexts(
            [_row(context, "failure", status="in_progress")],
            (context,),
            now=NOW,
        )
        assert failures == [context]
        assert unresolved == []

    def test_running_failure_row_expected_context_running_stays_unresolved(
        self,
    ) -> None:
        context = HISTORICAL_EXTERNAL_CONTEXTS[0]
        for conclusion in (None, "success"):
            failures, unresolved = evaluate_external_contexts(
                [_row(context, conclusion, status="in_progress")],
                (context,),
                now=NOW,
            )
            assert failures == [], conclusion
            assert unresolved == [context], conclusion

    def test_running_failure_row_in_run_job_outside_the_gates_reds(self) -> None:
        """Layer 3: a non-gate job of this run with a running failure row."""
        jobs = [
            *_all_gates("success"),
            _job("Some Other Job", "failure", status="in_progress"),
        ]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report
        assert "Some Other Job" in report

    def test_running_failure_row_in_run_strict_gate_reds_instead_of_pending(
        self,
    ) -> None:
        """Layer 1: a strict gate that reports failure is red, not pending."""
        gate = STRICT_GATE_JOBS[0]
        jobs = [
            _job(g, "success")
            for g in (*STRICT_GATE_JOBS, *SKIPPABLE_GATE_JOBS)
            if g != gate
        ]
        jobs.append(_job(gate, "failure", status="in_progress"))
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_running_failure_row_duplicate_job_name_keeps_the_failure(self) -> None:
        """A running failure row outranks a same-attempt running duplicate."""
        jobs = [
            *_all_gates("success"),
            _job("Some Other Job", "failure", status="in_progress"),
            _job("Some Other Job", None, status="in_progress"),
        ]
        code, report = evaluate(jobs)
        assert code == EXIT_FAILURE, report

    def test_running_failure_row_a_running_job_with_no_conclusion_is_not_a_verdict(
        self,
    ) -> None:
        """Layer 3 waits for an undecided row to carry a verdict (OMN-20066)."""
        jobs = [
            *_all_gates("success"),
            _job("Some Other Job", None, status="in_progress"),
        ]
        code, report = evaluate(jobs)
        assert code == EXIT_PENDING, report


class TestDraftReadySupersessionOmn19379:
    """Replay the #4039 shape and preserve refusals without a replacement."""

    def _fixture(self) -> dict[str, Any]:
        return json.loads(
            (
                REPO_ROOT / "tests/ci/fixtures/omn19379_draft_ready_replay.json"
            ).read_text()
        )

    def _evaluate(self, fixture: dict[str, Any]) -> tuple[int, str]:
        return evaluate(
            _all_gates(),
            check_runs=fixture["check_runs"],
            workflow_runs=fixture["workflow_runs"],
            pr_timeline=fixture["timeline"],
            head_sha=fixture["head_sha"],
            now=datetime(2026, 9, 24, 6, 12, tzinfo=UTC),
        )

    def test_4039_ready_green_clears_cancelled_draft_matrix(self) -> None:
        code, report = self._evaluate(self._fixture())
        assert code == EXIT_SUCCESS, report

    def test_unmatched_draft_failure_names_row_and_run(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][0]["name"] = "Unmatched draft gate"
        fixture["check_runs"][0]["conclusion"] = "failure"
        code, report = self._evaluate(fixture)
        assert code == EXIT_FAILURE, report
        assert (
            "draft_era_without_ready_counterpart: Unmatched draft gate run_id=35900000001"
            in report
        )

    def test_ready_failure_fails_on_first_poll(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][3]["conclusion"] = "failure"
        code, report = self._evaluate(fixture)
        assert code == EXIT_FAILURE, report
        assert "Tests (3.12, unit)" in report

    @pytest.mark.parametrize(
        "change",
        ["head", "workflow", "missing_timeline", "back_to_draft", "missing_run"],
    )
    def test_unproven_replacement_never_clears_cancelled_row(self, change: str) -> None:
        fixture = self._fixture()
        if change == "head":
            fixture["workflow_runs"][1]["head_sha"] = "other-head"
        elif change == "workflow":
            fixture["workflow_runs"][1]["workflow_id"] = 8
        elif change == "missing_timeline":
            fixture["timeline"] = []
        elif change == "back_to_draft":
            fixture["timeline"].append(
                {"event": "converted_to_draft", "created_at": "2026-09-24T05:00:00Z"}
            )
        else:
            fixture["workflow_runs"] = fixture["workflow_runs"][:1]
        code, report = self._evaluate(fixture)
        assert code != EXIT_SUCCESS, report

    def test_draft_rerun_timestamp_cannot_replace_ready_failure(self) -> None:
        fixture = self._fixture()
        draft = dict(fixture["check_runs"][3])
        draft.update(
            id=99,
            conclusion="success",
            started_at="2026-09-24T06:00:00Z",
            details_url="https://github.com/OmniNode-ai/omnibase_infra/actions/runs/35900000001/job/99",
        )
        fixture["check_runs"].append(draft)
        fixture["check_runs"][3]["conclusion"] = "failure"
        code, report = self._evaluate(fixture)
        assert code == EXIT_FAILURE, report

    def test_live_poller_fetches_timeline_and_passes_exact_head(self) -> None:
        steps = _load_workflow(CI_WORKFLOW)["jobs"]["ci-summary"]["steps"]
        poll = next(s for s in steps if str(s.get("name")).startswith("Poll run jobs"))
        assert "PR_NUMBER" in poll["env"]
        assert "issues/${PR_NUMBER}/timeline" in poll["run"]
        assert "--pr-timeline-file pr_timeline.json" in poll["run"]
        assert '--head-sha "${HEAD_SHA}"' in poll["run"]

    @pytest.mark.parametrize("event", ["pull_request", "push", "pull_request_target"])
    def test_draft_creation_era_includes_push_runs(self, event: str) -> None:
        fixture = self._fixture()
        fixture["workflow_runs"][0]["event"] = event
        code, report = self._evaluate(fixture)
        assert code == EXIT_SUCCESS, report

    def test_ready_matrix_pending_cannot_be_hidden(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][3].update(status="in_progress", conclusion=None)
        code, report = self._evaluate(fixture)
        assert code == EXIT_PENDING, report
        assert "draft_era_ready_counterpart_pending" in report

    def test_earlier_ready_cycle_is_not_draft_era(self) -> None:
        fixture = self._fixture()
        fixture["timeline"] = [
            {"event": "ready_for_review", "created_at": "2026-09-24T02:00:00Z"},
            {"event": "converted_to_draft", "created_at": "2026-09-24T03:10:00Z"},
            {"event": "ready_for_review", "created_at": "2026-09-24T03:30:00Z"},
        ]
        code, report = self._evaluate(fixture)
        assert code != EXIT_SUCCESS, report

    def test_ready_failure_is_immediate_even_with_readable_completion(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][3].update(
            conclusion="failure", completed_at="2026-09-24T06:11:59Z"
        )
        code, report = self._evaluate(fixture)
        assert code == EXIT_FAILURE, report

    def test_summary_never_waits_for_its_own_ready_row(self) -> None:
        fixture = self._fixture()
        for i, run_id in [(100, 35900000001), (101, 35900000002)]:
            fixture["check_runs"].append(
                {
                    "id": i,
                    "name": "CI Summary",
                    "head_sha": fixture["head_sha"],
                    "status": "completed" if i == 100 else "in_progress",
                    "conclusion": "cancelled" if i == 100 else None,
                    "details_url": f"https://github.com/OmniNode-ai/omnibase_infra/actions/runs/{run_id}/job/{i}",
                }
            )
        code, report = self._evaluate(fixture)
        assert code == EXIT_SUCCESS, report

    def test_passed_draft_row_without_ready_counterpart_is_not_refused(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][0]["name"] = "Draft only gate"
        fixture["check_runs"][0]["conclusion"] = "success"
        code, report = self._evaluate(fixture)
        assert code == EXIT_SUCCESS, report
        assert "draft_era_without_ready_counterpart" not in report

    def test_cancelled_draft_row_waits_while_ready_run_is_in_flight(self) -> None:
        fixture = self._fixture()
        fixture["check_runs"][0]["name"] = "Not yet created gate"
        fixture["workflow_runs"][1]["status"] = "in_progress"
        code, report = self._evaluate(fixture)
        assert code == EXIT_PENDING, report
        assert "draft_era_without_ready_counterpart" not in report


class TestDevBaseExternalContextsOmn17427:
    """The base-scoped mechanism outlives its one member.

    OMN-22478, operator RULING 2026-11-05T20:27:56Z, took the Hostile Review
    Thread Gate out of what holds a merge, so the set is empty and every base
    asserts the same tuple. The mechanism is kept for the gate's return.
    """

    def test_the_set_is_empty_and_scoping_changes_nothing(self) -> None:
        assert frozenset() == DEV_BASE_ONLY_CONTEXTS
        for base in ("dev", "main", ""):
            assert scoped_to_base(EXPECTED_EXTERNAL_CONTEXTS, base) == (
                EXPECTED_EXTERNAL_CONTEXTS
            )
        assert scoped_to_base((), "dev") == ()

    def test_the_ci_workflow_passes_the_base_ref(self) -> None:
        text = (
            Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
        ).read_text()
        assert "BASE_REF: ${{ github.base_ref }}" in text
        assert '--base-ref "${BASE_REF}"' in text


def _omn20522_parse(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _omn20522_snapshot(
    case: str, at: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base = Path(__file__).resolve().parent / "fixtures" / "omn20522"
    instant = _omn20522_parse(at)
    raw_checks = json.loads((base / f"case_{case}_check_runs.json").read_text())
    raw_runs = json.loads((base / f"case_{case}_workflow_runs.json").read_text())
    check_runs: list[dict[str, Any]] = []
    for raw in raw_checks:
        row = dict(raw)
        if _omn20522_parse(str(row["started_at"])) > instant:
            continue
        completed = row.get("completed_at")
        if completed is not None and _omn20522_parse(str(completed)) > instant:
            row["status"] = "in_progress"
            row["conclusion"] = None
            row["completed_at"] = None
        check_runs.append(row)
    workflow_runs: list[dict[str, Any]] = []
    for raw in raw_runs:
        run = dict(raw)
        if _omn20522_parse(str(run["created_at"])) > instant:
            continue
        if _omn20522_parse(str(run["updated_at"])) > instant:
            if (
                int(run.get("run_attempt", 1)) > 1
                and _omn20522_parse(str(run["run_started_at"])) > instant
            ):
                run["status"] = "completed"
                run["run_attempt"] = 1
                run["run_started_at"] = run["created_at"]
            else:
                run["status"] = "in_progress"
                run["conclusion"] = None
        workflow_runs.append(run)
    return check_runs, workflow_runs


class TestOmnL4WaitProducerRunOmn20522:
    N = "DB ownership CI twin (B1)"
    CASE_A_AT = "2026-10-04T09:28:15Z"
    CASE_B_AT = "2026-10-04T05:30:40Z"

    def _evaluate(
        self,
        rows: list[dict[str, Any]],
        runs: list[dict[str, Any]] | None,
        at: str,
        jobs: list[dict[str, object]] | None = None,
    ) -> tuple[int, str]:
        return evaluate(
            _all_gates() if jobs is None else jobs,
            check_runs=rows,
            workflow_runs=runs,
            external_contexts=(self.N,),
            now=_omn20522_parse(at),
        )

    def _in_progress_gates(self) -> list[dict[str, object]]:
        return [_job(str(j["name"]), None, status="in_progress") for j in _all_gates()]

    def test_omn_l4_wait_case_a_replacement_in_flight_is_pending(self) -> None:
        rows, runs = _omn20522_snapshot("a", self.CASE_A_AT)
        n_rows = [r for r in rows if r["name"] == self.N]
        latest = max(n_rows, key=lambda r: str(r["started_at"]))
        assert latest["conclusion"] == "cancelled"
        age = _omn20522_parse(self.CASE_A_AT) - _omn20522_parse(
            str(latest["completed_at"])
        )
        assert age > timedelta(seconds=CANCELLED_SUPERSESSION_GRACE_S)
        code, report = self._evaluate(rows, runs, self.CASE_A_AT)
        assert code == EXIT_PENDING, report

    def test_omn_l4_wait_case_a_without_workflow_runs_fails(self) -> None:
        rows, _runs = _omn20522_snapshot("a", self.CASE_A_AT)
        code, report = self._evaluate(rows, None, self.CASE_A_AT)
        assert code == EXIT_FAILURE, report

    def test_omn_l4_wait_case_b_in_progress_gates_are_pending(self) -> None:
        rows, runs = _omn20522_snapshot("b", self.CASE_B_AT)
        code, report = self._evaluate(
            rows, runs, self.CASE_B_AT, jobs=self._in_progress_gates()
        )
        assert code == EXIT_PENDING, report

    @pytest.mark.parametrize("variant", ["absent", "queued", "in_progress"])
    def test_omn_l4_wait_case_b_producer_row_absent_or_nonterminal_is_pending(
        self, variant: str
    ) -> None:
        rows, runs = _omn20522_snapshot("b", self.CASE_B_AT)
        if variant == "absent":
            rows = [r for r in rows if r["name"] != self.N]
        else:
            rows = [
                {**r, "status": variant, "conclusion": None, "completed_at": None}
                if r["name"] == self.N
                else r
                for r in rows
            ]
        code, report = self._evaluate(
            rows, runs, self.CASE_B_AT, jobs=self._in_progress_gates()
        )
        assert code == EXIT_PENDING, report

    @pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
    def test_omn_l4_wait_case_a_terminal_stale_no_unfinished_replacement_fails(
        self, conclusion: str
    ) -> None:
        rows, runs = _omn20522_snapshot("a", self.CASE_A_AT)
        rows = [
            {**r, "conclusion": conclusion} if r["name"] == self.N else r for r in rows
        ]
        runs = [
            {**r, "status": "completed"} if r["id"] == 37191705833 else r for r in runs
        ]
        later = _omn20522_parse(self.CASE_A_AT) + timedelta(days=1)
        code, report = evaluate(
            _all_gates(),
            check_runs=rows,
            workflow_runs=runs,
            external_contexts=(self.N,),
            now=later,
        )
        assert code == EXIT_FAILURE, report

    @pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out"])
    def test_omn_l4_wait_case_a_unfinished_run_of_other_producer_fails(
        self, conclusion: str
    ) -> None:
        rows, runs = _omn20522_snapshot("a", self.CASE_A_AT)
        rows = [
            {**r, "conclusion": conclusion} if r["name"] == self.N else r for r in rows
        ]
        runs = [{**r, "workflow_id": 1} if r["id"] == 37191705833 else r for r in runs]
        later = _omn20522_parse(self.CASE_A_AT) + timedelta(days=1)
        code, report = evaluate(
            _all_gates(),
            check_runs=rows,
            workflow_runs=runs,
            external_contexts=(self.N,),
            now=later,
        )
        assert code == EXIT_FAILURE, report

    def test_omn_l4_wait_case_a_unfinished_run_other_event_fails(self) -> None:
        rows, runs = _omn20522_snapshot("a", self.CASE_A_AT)
        runs = [
            {**r, "event": "workflow_dispatch"} if r["id"] == 37191705833 else r
            for r in runs
        ]
        later = _omn20522_parse(self.CASE_A_AT) + timedelta(days=1)
        code, report = evaluate(
            _all_gates(),
            check_runs=rows,
            workflow_runs=runs,
            external_contexts=(self.N,),
            now=later,
        )
        assert code == EXIT_FAILURE, report

    def test_omn_l4_wait_nonterminal_producer_row_never_decides(self) -> None:
        rows, runs = _omn20522_snapshot("a", self.CASE_A_AT)
        rows = [
            {
                **r,
                "status": "in_progress",
                "conclusion": None,
                "completed_at": None,
            }
            if r["name"] == self.N
            else r
            for r in rows
        ]
        later = _omn20522_parse(self.CASE_A_AT) + timedelta(days=1)
        code, report = evaluate(
            _all_gates(),
            check_runs=rows,
            workflow_runs=runs,
            external_contexts=(self.N,),
            now=later,
        )
        assert code == EXIT_PENDING, report

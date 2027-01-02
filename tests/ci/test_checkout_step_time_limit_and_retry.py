# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Exercise the shared checkout step in ci.yml, including both failure paths."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml"
JOBS = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]

# The original checkout inputs, independent of the workflow under test.
RETRY_JOBS: dict[str, dict[str, str]] = {
    "ai-slop-check": {"CHECKOUT_DEPTH": "0"},
    "application-database-domain-enforcement": {"CHECKOUT_DEPTH": "0"},
    "arch-invariants": {},
    "bus-acl-boundary": {},
    "canonical-file-shape": {"CHECKOUT_DEPTH": "0"},
    "canonical-handler-shape-gate": {"CHECKOUT_DEPTH": "0"},
    "ci-cascade-reason-graph": {},
    "ci-evidence-policy": {},
    "ci-summary": {},
    "compliance": {},
    "compose-required-env-coverage": {},
    "contract-path-preflight": {},
    "contract-sync-gate": {},
    "core-validators": {"CHECKOUT_DEPTH": "0"},
    "customer-path-boundary": {},
    "delegation-seam-gate": {},
    "demo-loop-gate": {},
    "dep-provenance-lineage-gate": {},
    "detect-changes": {"CHECKOUT_DEPTH": "0"},
    "effect-assertion-gate": {},
    "event-chain-gate": {},
    "exposed-identifier-gate": {},
    "fingerprint-check": {},
    "infra-node-handler-ownership": {},
    "integration-guard": {},
    "kafka-boundary-compat": {"CHECKOUT_PATH": "omnibase_infra"},
    "lab-probe-windows": {},
    "laptop-profile-paths": {"CHECKOUT_DEPTH": "0"},
    "lint": {},
    "lockfile-cve-scan": {"CHECKOUT_DEPTH": "0"},
    "lockfile-registry-allowlist": {},
    "migration-freeze": {"CHECKOUT_DEPTH": "2"},
    "migration-integration": {},
    "migration-required-check": {"CHECKOUT_DEPTH": "0"},
    "no-noncanonical-lifecycle-classes": {},
    "no-plugin-daemon-classes-gate": {"CHECKOUT_DEPTH": "2"},
    "node-boundary-imports": {"CHECKOUT_DEPTH": "0"},
    "node-migration-declaration-check": {"CHECKOUT_DEPTH": "0"},
    "onex-validation": {},
    "overlay-main-endpoints": {},
    "pin-reachability": {},
    "plugin-env-service-completeness": {},
    "public-runner-placement": {"CHECKOUT_DEPTH": "0"},
    "reconciler-movement-proof": {},
    "runtime-profiles-validator": {},
    "schema-handshake": {"CHECKOUT_DEPTH": "0", "CHECKOUT_PATH": "omnibase_infra"},
    "service-integration-suites": {},
    "shape-gate-independence": {},
    "skip-count-ratchet": {},
    "stack-shape": {"CHECKOUT_DEPTH": "0"},
    "subscribe-wiring-health": {},
    "test-failure-ratchet": {
        "CHECKOUT_REF": "refs/heads/dev",
        "CHECKOUT_SPARSE": "config/validation/test-failure-baseline.yaml\nscripts/check_test_failure_ratchet.py",
    },
    "test-parallel": {"CHECKOUT_DEPTH": "0"},
    "topic-drift-check": {"CHECKOUT_PATH": "omnibase_infra"},
    "topic-gates": {},
    "trivyignore-expiry-check": {},
    "validate-validator-requirements": {},
    "version-pin-check": {},
    "wiring-report-ratchet": {"CHECKOUT_DEPTH": "0"},
}
RATCHET_HEAD = {
    "CHECKOUT_PATH": "pr-head",
    "CHECKOUT_SPARSE": "scripts/check_test_failure_ratchet.py",
}


def _checkout(job: str, step_id: str = "checkout") -> dict[str, Any]:
    matches = [s for s in JOBS[job]["steps"] if s.get("id") == step_id]
    assert len(matches) == 1, (job, step_id)
    return matches[0]


def test_checkout_coverage_does_not_shrink() -> None:
    assert "lockfile-cve-scan" in RETRY_JOBS
    assert {
        job
        for job, data in JOBS.items()
        for step in data.get("steps", [])
        if step.get("id") == "checkout"
    } == set(RETRY_JOBS)
    native = {
        job
        for job, data in JOBS.items()
        for step in data.get("steps", [])
        if step.get("uses", "").startswith("actions/checkout@")
        and "repository" not in step.get("with", {})
    }
    assert not native


@pytest.mark.parametrize("job", sorted(RETRY_JOBS))
def test_one_shared_fatal_step_per_checkout(job: str) -> None:
    shared = _checkout("lockfile-cve-scan")["run"]
    ids = ["checkout", "checkout_2"] if job == "test-failure-ratchet" else ["checkout"]
    steps = [s for s in JOBS[job]["steps"] if s.get("run") == shared]
    assert [s["id"] for s in steps] == ids
    # Preserve the policy of the existing post-verdict reporting job.
    assert JOBS[job].get("continue-on-error", False) is (
        job == "ci-cascade-reason-graph"
    )
    condition = {
        "skip-count-ratchet": "steps.decide.outputs.ratchet == 'true'",
        "topic-gates": "${{ !cancelled() }}",
    }.get(job)
    for step in steps:
        expected = RATCHET_HEAD if step["id"] == "checkout_2" else RETRY_JOBS[job]
        assert step.get("env", {}) == expected
        assert step["shell"] == "bash"
        assert step.get("if") == condition
        assert "continue-on-error" not in step
        assert "timeout-minutes" not in step or step["timeout-minutes"] > 4
    # Even two failed attempts and the termination grace periods must fit.
    assert len(steps) * 2 * (120 + 5) < JOBS[job]["timeout-minutes"] * 60


def _run_checkout(
    tmp_path: Path, step: dict[str, Any], failures: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the workflow's shell, replacing only the timer and network-facing Git."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "timeout").write_text(
        """#!/bin/bash
echo "timer $1 $2 $3" >> "$TRACE"
shift 3
exec "$@"
"""
    )
    (tools / "git").write_text(
        """#!/bin/bash
set -eu
echo "$*" >> "$TRACE"
case "$1" in
  init) mkdir .git ;;
  remote) if [[ "$FAILURES" == remote ]]; then exit 2; fi ;;
  fetch)
    if [[ "$FAILURES" == fetch ]]; then exit 128; fi
    if [[ "$FAILURES" == repeat-timeout ]]; then exit 124; fi
    if [[ "$FAILURES" == timeout && ! -f "$TRACE.once" ]]; then
      touch "$TRACE.once" partial
      exit 124
    fi ;;
  sparse-checkout)
    if [[ "$FAILURES" == sparse ]]; then exit 3; fi
    cat >> "$TRACE" ;;
  checkout)
    if [[ "$FAILURES" == checkout ]]; then exit 1; fi
    touch checked-out ;;
esac
"""
    )
    if failures == "publish":
        (tools / "mv").write_text("#!/bin/bash\nexit 4\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    trace = tmp_path / "trace"
    trace.touch()
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        cwd=workspace,
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_WORKSPACE": str(workspace),
            "GITHUB_SERVER_URL": "https://example.invalid",
            "GITHUB_REPOSITORY": "example/project",
            "GITHUB_SHA": "a" * 40,
            "TRACE": str(trace),
            "FAILURES": failures,
            **{k: str(v) for k, v in step.get("env", {}).items()},
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return result, trace.read_text().splitlines()


@pytest.mark.parametrize(
    ("failure", "attempts", "status"),
    [
        ("", 1, 0),
        ("timeout", 2, 0),
        ("repeat-timeout", 2, 124),
        ("fetch", 2, 128),
        ("checkout", 2, 1),
        ("publish", 1, 4),
    ],
)
def test_retry_outcomes(
    tmp_path: Path, failure: str, attempts: int, status: int
) -> None:
    result, trace = _run_checkout(tmp_path, _checkout("lockfile-cve-scan"), failure)
    assert result.returncode == status, result.stderr
    assert [
        line
        for line in result.stdout.splitlines()
        if line.startswith("Checkout attempt")
    ] == [f"Checkout attempt {i} of 2" for i in range(1, attempts + 1)]
    success = status == 0
    assert [s for s in trace if s.startswith("timer ")] == [
        "timer --verbose --kill-after=5s 120s"
    ] * attempts
    assert trace.count("init -q") == attempts
    assert (
        trace.count("remote add origin https://example.invalid/example/project.git")
        == attempts
    )
    assert (
        trace.count(
            "fetch --tags origin +refs/heads/*:refs/remotes/origin/* " + "a" * 40
        )
        == attempts
    )
    workspace = tmp_path / "workspace"
    assert (workspace / "checked-out").exists() is success
    assert (workspace / ".git").is_dir() is success
    assert not (workspace / "partial").exists()
    if success:
        assert trace[-1] == "checkout --detach " + "a" * 40


@pytest.mark.parametrize(
    ("job", "step_id", "depth", "path", "ref"),
    [
        ("migration-freeze", "checkout", 2, ".", ""),
        ("migration-integration", "checkout", 1, ".", ""),
        ("no-plugin-daemon-classes-gate", "checkout", 2, ".", ""),
        ("kafka-boundary-compat", "checkout", 1, "omnibase_infra", ""),
        ("test-failure-ratchet", "checkout", 1, ".", "refs/heads/dev"),
        ("test-failure-ratchet", "checkout_2", 1, "pr-head", ""),
    ],
)
def test_checkout_inputs_survive_a_retry(
    tmp_path: Path, job: str, step_id: str, depth: int, path: str, ref: str
) -> None:
    result, trace = _run_checkout(tmp_path, _checkout(job, step_id), "timeout")
    assert result.returncode == 0, result.stderr
    assert trace.count(f"fetch --no-tags --depth={depth} origin {ref or 'a' * 40}") == 2
    assert trace[-1] == "checkout --detach " + ("FETCH_HEAD" if ref else "a" * 40)
    assert (tmp_path / "workspace" / path / "checked-out").exists()
    if job == "test-failure-ratchet":
        assert "sparse-checkout set --no-cone --stdin" in trace
        assert "scripts/check_test_failure_ratchet.py" in trace
        assert ("config/validation/test-failure-baseline.yaml" in trace) is bool(ref)


def test_never_publishes_into_a_populated_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    existing = workspace / ".existing"
    existing.write_text("keep")
    result, trace = _run_checkout(tmp_path, _checkout("lockfile-cve-scan"), "")
    assert result.returncode != 0
    assert not trace
    assert existing.read_text() == "keep"


@pytest.mark.parametrize(("failure", "status"), [("remote", 2), ("sparse", 3)])
def test_setup_failure_is_fatal(tmp_path: Path, failure: str, status: int) -> None:
    result, trace = _run_checkout(tmp_path, _checkout("test-failure-ratchet"), failure)
    assert result.returncode == status
    assert trace.count("init -q") == 2
    assert not any(s.startswith("checkout ") for s in trace)
    assert not list((tmp_path / "workspace").iterdir())

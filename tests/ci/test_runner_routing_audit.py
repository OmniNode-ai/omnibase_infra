# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_core.validators.no_unguarded_git_subprocess import scrub_git_location_env

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "audit-runner-routing.py"
POLICY = REPO_ROOT / "config" / "runner_routing_policy.yaml"


def _nuc_policy_override(policy):
    """Find the declared NUC exclusion without repeating private inventory."""
    exclusions = [
        (repo, entry)
        for repo, entry in policy["trusted_runner_variable"][
            "repository_overrides"
        ].items()
        if "NUC" in entry["revert_when"]
    ]
    assert len(exclusions) == 1
    return exclusions[0]


def test_nuc_policy_requires_amd64_and_fresh_activation_evidence() -> None:
    policy = _load_script()._load_policy(POLICY)
    _, override = _nuc_policy_override(policy)
    assert json.loads(override["expected_json"]) == [
        "self-hosted",
        "omnibase-ci",
        "arch-amd64",
    ]
    gate = override["activation_gate"]
    assert gate["sustained_min_span_seconds"] == 5400
    for criterion in (
        "sustained_samples",
        "capacity_budget",
        "positive_control_acceptance",
    ):
        assert "arch-amd64" in gate[criterion]


@pytest.mark.parametrize(
    "labels",
    [
        ["self-hosted", "omnibase-ci", "arch-amd64"],
        ["self-hosted", "omnibase-ci"],
        ["self-hosted", "omnibase-ci", "arch-arm64"],
        [["self-hosted", "omnibase-ci"], ["self-hosted", "omnibase-ci", "arch-amd64"]],
        None,
    ],
    ids=["eligible", "broad", "arm64", "both-values", "missing-shadow"],
)
def test_nuc_policy_audit_accepts_only_amd64_shadow(monkeypatch, labels) -> None:
    module = _load_script()
    policy = module._load_policy(POLICY)
    name = policy["trusted_runner_variable"]["name"]
    repo, _ = _nuc_policy_override(policy)

    def variables(args):
        if args == ["--org", "OmniNode-ai"]:
            return [{"name": name, "value": '["ubuntu-latest"]'}]
        assert args == ["--repo", f"OmniNode-ai/{repo}"]
        return [] if labels is None else [{"name": name, "value": json.dumps(labels)}]

    monkeypatch.setattr(module, "_variables", variables)
    findings = module._audit_trusted_style_variable(
        policy["trusted_runner_variable"], [repo]
    )
    assert (findings == []) == (labels == ["self-hosted", "omnibase-ci", "arch-amd64"])


def _load_script():
    spec = importlib.util.spec_from_file_location("audit_runner_routing", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_repository_inventory_uses_paginated_rest_not_graphql(monkeypatch) -> None:
    module = _load_script()
    calls = []

    def read(args, timeout=20):
        calls.append(args)
        return _GhResult(
            json.dumps(
                [
                    [{"name": "private", "private": True, "archived": False}],
                    [
                        {"name": "public", "private": False, "archived": False},
                        {"name": "retired", "private": True, "archived": True},
                    ],
                ]
            )
        )

    monkeypatch.setattr(module, "_run_gh", read)
    assert module._live_repository_visibility() == [
        ("private", True),
        ("public", False),
    ]
    assert calls == [
        ["api", "--paginate", "--slurp", "orgs/OmniNode-ai/repos?type=all&per_page=100"]
    ]


def test_sparse_default_branch_read_needs_no_graphql(monkeypatch, tmp_path) -> None:
    """Exercise the production Git reader against a local default branch."""
    import subprocess

    module = _load_script()
    origin = tmp_path / "origin"
    origin.mkdir()
    git_args = ["git", f"--git-dir={origin / '.git'}", f"--work-tree={origin}"]

    def git(*args):
        return subprocess.run(
            [*git_args, *args],
            check=True,
            capture_output=True,
            text=True,
            env=scrub_git_location_env(os.environ),
        )

    git("init", "--initial-branch=dev", str(origin))
    workflows = origin / ".github/workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text("jobs:\n  build:\n    runs-on: ubuntu-latest\n")
    (workflows / "deploy.yaml").write_text("name: deploy\n")
    (workflows / "README.md").write_text("ignored\n")
    (workflows / "nested.yml").mkdir()
    (workflows / "nested.yml/ignored.yml").write_text("name: nested\n")
    (origin / "unrelated.txt").write_text("not a workflow\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Audit Test",
        "-c",
        "user.email=audit@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    monkeypatch.setattr(module, "_repository_url", lambda org, repo: str(origin))
    monkeypatch.setattr(
        module, "_run_gh", lambda *args, **kwargs: pytest.fail("API workflow read")
    )

    assert module._default_branch_workflow_texts("fixture") == {
        ".github/workflows/ci.yml": "jobs:\n  build:\n    runs-on: ubuntu-latest\n",
        ".github/workflows/deploy.yaml": "name: deploy\n",
    }
    git("rm", "-r", ".github")
    git(
        "-c",
        "user.name=Audit Test",
        "-c",
        "user.email=audit@example.invalid",
        "commit",
        "-m",
        "no workflows",
    )
    assert module._default_branch_workflow_texts("fixture") == {}


def test_transport_refusal_is_named_infrastructure_and_keeps_other_findings(
    monkeypatch, tmp_path, capsys
) -> None:
    module = _load_script()
    monkeypatch.setattr(
        module,
        "audit_github_variables",
        lambda policy: [module.Finding("fixture", "drift")],
    )

    def refused(*args):
        raise module.GitHubReadError("RUNNER_AUDIT_TRANSPORT: timed out")

    monkeypatch.setattr(module, "audit_scoped_variables", refused)
    monkeypatch.setattr(module, "audit_private_repo_hosted_placement", refused)
    code, output, counts = _run_main(module, monkeypatch, tmp_path, capsys)
    assert code == 1
    assert "RUNNER_AUDIT_TRANSPORT" in output
    assert "Runner routing drift::fixture: drift" in output
    assert "unreadable=2" in counts


def test_workflow_uses_run_token_and_keeps_privileged_reads_explicit() -> None:
    import yaml

    workflow = yaml.safe_load(RUNNER_ROUTING_AUDIT_WORKFLOW.read_text())
    steps = workflow["jobs"]["audit"]["steps"]
    live = next(s for s in steps if s.get("id") == "github_vars")
    assert live["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert live["env"]["RUNNER_AUDIT_ORG_TOKEN"] == "${{ secrets.CROSS_REPO_PAT }}"
    marker = next(
        s for s in steps if s.get("name") == "Runner audit infrastructure error"
    )
    assert "always()" in marker["if"]
    assert "steps.github_vars.outputs.unreadable" in marker["if"]


@pytest.mark.parametrize("marked", [False, True])
def test_ci_summary_reports_infrastructure_separately_without_passing(marked) -> None:
    from scripts.ci.ci_summary_gate import evaluate

    name = "runner-routing-audit / Runner Routing Audit"
    code, report = evaluate(
        [
            {
                "name": name,
                "status": "completed",
                "conclusion": "failure",
                "steps": [
                    {
                        "name": "Runner audit infrastructure error",
                        "conclusion": "failure" if marked else "skipped",
                    }
                ],
            }
        ],
        strict_gates=(name,),
        skippable_gates=(),
    )
    assert code == 1
    assert ("infrastructure errors:" in report) is marked


def test_variable_reads_use_org_token_but_same_repo_content_uses_run_token(
    monkeypatch,
) -> None:
    module = _load_script()
    monkeypatch.setenv("GH_TOKEN", "fixture-run-token")
    monkeypatch.setenv("RUNNER_AUDIT_ORG_TOKEN", "fixture-org-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "OmniNode-ai/omnibase_infra")
    assert (
        module._github_env(repository="OmniNode-ai/omnibase_infra")["GH_TOKEN"]
        == "fixture-run-token"
    )
    assert (
        module._github_env(repository="OmniNode-ai/private")["GH_TOKEN"]
        == "fixture-org-token"
    )
    # Variables metadata needs Variables:read, which GITHUB_TOKEN cannot grant.
    assert module._github_env()["GH_TOKEN"] == "fixture-org-token"


def test_an_empty_repository_is_a_positive_empty_workflow_read(
    monkeypatch, tmp_path
) -> None:
    module = _load_script()
    origin = tmp_path / "empty"
    subprocess.run(
        [
            "git",
            f"--git-dir={origin / '.git'}",
            f"--work-tree={origin}",
            "init",
            "--initial-branch=dev",
            str(origin),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_git_location_env(os.environ),
    )
    monkeypatch.setattr(module, "_repository_url", lambda org, repo: str(origin))
    monkeypatch.setattr(
        module, "_run_gh", lambda *args, **kwargs: pytest.fail("unexpected API read")
    )
    assert module._default_branch_workflow_texts("empty") == {}


@pytest.mark.parametrize("body", ["", "{}", "[null]", '[{"name":"X"}]'])
def test_unread_variable_response_is_infrastructure(monkeypatch, body) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "_run_gh", lambda *args, **kwargs: _GhResult(body))
    with pytest.raises(module.GitHubReadError, match="RUNNER_AUDIT_RESPONSE"):
        module._read_variables(["--org", "fixture"])


def test_ci_summary_does_not_reuse_a_previous_attempt_infrastructure_marker() -> None:
    from scripts.ci.ci_summary_gate import evaluate

    name = "runner-routing-audit / Runner Routing Audit"
    code, report = evaluate(
        [
            {
                "name": name,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "failure",
                "steps": [
                    {
                        "name": "Runner audit infrastructure error",
                        "conclusion": "failure",
                    }
                ],
            },
            {
                "name": name,
                "run_attempt": 2,
                "status": "completed",
                "conclusion": "success",
            },
        ],
        run_attempt=2,
        strict_gates=(name,),
        skippable_gates=(),
    )
    assert code == 0
    assert "infrastructure errors:" not in report


def test_local_workflow_audit_rejects_unallowlisted_hosted_runner(
    tmp_path: Path,
) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "bad.yml").write_text(
        "name: bad\njobs:\n  test:\n    runs-on: ubuntu-latest\n",
        encoding="utf-8",
    )
    policy = {"hosted_runner_allowlist": []}

    findings = module.audit_local_workflows(policy, tmp_path)

    assert len(findings) == 1
    # OMN-18031: the scope gained the job name when this check moved from a
    # whole-file regex to a per-job read of the parsed runs-on value. A file
    # can pin several jobs and only some of them wrongly, so the file alone was
    # never enough to act on.
    assert findings[0].scope == ".github/workflows/bad.yml:test"
    assert "OMNI_RUNNER_SELECTOR_V1" in findings[0].message


def test_local_workflow_audit_honors_explicit_allowlist(tmp_path: Path) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "fork-only.yml").write_text(
        "name: fork-only\njobs:\n  verify:\n    runs-on: ubuntu-latest\n",
        encoding="utf-8",
    )
    policy = {
        "hosted_runner_allowlist": [
            {"path": ".github/workflows/fork-only.yml", "reason": "fork-only"}
        ]
    }

    assert module.audit_local_workflows(policy, tmp_path) == []


def test_local_workflow_audit_rejects_dev_base_shortcut(tmp_path: Path) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "bad.yml").write_text(
        """name: bad
jobs:
  test:
    runs-on: >-
      ${{
        (github.event_name == 'pull_request' && github.base_ref == 'dev')
        && fromJSON(vars.OMNI_PUBLIC_PR_RUNS_ON_JSON)
        || fromJSON(vars.OMNI_TRUSTED_CI_RUNS_ON_JSON)
      }}
""",
        encoding="utf-8",
    )

    findings = module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path)

    assert len(findings) == 2
    assert "dev-base shortcut" in findings[0].message
    assert "head repository differs" in findings[1].message


def test_local_workflow_audit_rejects_public_runner_for_every_pr(
    tmp_path: Path,
) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "bad.yml").write_text(
        """name: bad
jobs:
  test:
    runs-on: >-
      ${{
        github.event_name == 'pull_request'
        && fromJSON(vars.OMNI_PUBLIC_PR_RUNS_ON_JSON)
        || fromJSON(vars.OMNI_TRUSTED_CI_RUNS_ON_JSON)
      }}
""",
        encoding="utf-8",
    )

    findings = module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path)

    assert len(findings) == 1
    assert "head repository differs" in findings[0].message


def test_runner_variable_selection_is_fork_aware() -> None:
    module = _load_script()

    assert (
        module.runner_variable_for_event(
            "pull_request", "OmniNode-ai/omnibase_infra", "OmniNode-ai/omnibase_infra"
        )
        == "OMNI_TRUSTED_CI_RUNS_ON_JSON"
    )
    assert (
        module.runner_variable_for_event(
            "pull_request", "contributor/omnibase_infra", "OmniNode-ai/omnibase_infra"
        )
        == "OMNI_PUBLIC_PR_RUNS_ON_JSON"
    )
    assert (
        module.runner_variable_for_event("push", None, "OmniNode-ai/omnibase_infra")
        == "OMNI_TRUSTED_CI_RUNS_ON_JSON"
    )
    assert (
        module.runner_variable_for_event(
            "merge_group",
            None,
            "OmniNode-ai/omnibase_infra",
            merge_group_variable="OMNI_REQUIRED_CI_RUNS_ON_JSON",
        )
        == "OMNI_REQUIRED_CI_RUNS_ON_JSON"
    )


def test_repository_workflows_follow_fork_aware_runner_policy() -> None:
    module = _load_script()
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))

    assert module.audit_local_workflows(policy, REPO_ROOT) == []


def test_local_workflow_audit_rejects_pull_request_target(tmp_path: Path) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "bad.yml").write_text(
        """name: bad
on: pull_request_target
jobs:
  test:
    runs-on: ubuntu-latest
""",
        encoding="utf-8",
    )

    findings = module.audit_local_workflows(
        {
            "hosted_runner_allowlist": [
                {"path": ".github/workflows/bad.yml", "reason": "test"}
            ]
        },
        tmp_path,
    )

    assert len(findings) == 1
    assert "pull_request_target is prohibited" in findings[0].message


_CALLER = ".github/workflows/call-repo-evidence-gate.yml"
_PINNED = "OmniNode-ai/omnibase_core/.github/workflows/receipt-gate.yml@" + "a" * 40


def _caller_text(
    *,
    trigger: str = "pull_request",
    permissions: str = "  contents: read\n  pull-requests: read\n",
    job: str | None = None,
) -> str:
    body = job or f"    uses: {_PINNED}\n    with:\n      evidence-source: caller\n"
    return (
        f"name: Repo Evidence Gate\non:\n  {trigger}:\n    branches: [dev]\n"
        f"permissions:\n{permissions}jobs:\n  repo-evidence:\n{body}"
    )


def _write_caller(tmp_path: Path, text: str) -> None:
    caller = tmp_path / _CALLER
    caller.parent.mkdir(parents=True)
    caller.write_text(text, encoding="utf-8")


def test_pull_request_target_is_prohibited_even_with_a_stale_exception(
    tmp_path: Path,
) -> None:
    module = _load_script()
    _write_caller(tmp_path, _caller_text(trigger="pull_request_target"))
    findings = module.audit_local_workflows(
        {
            "pull_request_target_exception": {
                "path": _CALLER,
                "ruling": "old ruling",
                "reason": "old reason",
            }
        },
        tmp_path,
    )

    assert any(
        f.scope == _CALLER and "pull_request_target is prohibited" in f.message
        for f in findings
    ), findings


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        pytest.param(
            _caller_text(trigger="push"),
            "only the pull_request trigger",
            id="wrong-trigger",
        ),
        pytest.param(
            _caller_text(permissions="  contents: write\n"),
            "read-only",
            id="write-permission",
        ),
        pytest.param(
            _caller_text(permissions="  contents: read\n"),
            "",
            id="read-only-is-fine",
        ),
        pytest.param(
            _caller_text(
                job="    runs-on: ubuntu-latest\n    steps:\n      - run: x\n"
            ),
            "reusable workflow",
            id="inline-steps",
        ),
        pytest.param(
            _caller_text(job=f"    uses: {_PINNED}\n    secrets: inherit\n"),
            "secrets",
            id="inherits-secrets",
        ),
        pytest.param(
            _caller_text(
                job="    uses: OmniNode-ai/omnibase_core/.github/workflows/receipt-gate.yml@dev\n"
            ),
            "full-SHA",
            id="unpinned",
        ),
    ],
)
def test_repo_evidence_caller_stays_a_pinned_read_only_pull_request_call(
    tmp_path: Path, text: str, needle: str
) -> None:
    module = _load_script()
    _write_caller(tmp_path, text)
    findings = module.audit_local_workflows({}, tmp_path)

    if not needle:
        assert findings == []
        return
    assert any(needle in f.message for f in findings), [f.message for f in findings]


def test_policy_has_no_pull_request_target_exception() -> None:
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    assert "pull_request_target_exception" not in policy


def test_no_workflow_mentions_pull_request_target() -> None:
    carriers = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / ".github" / "workflows").iterdir()
        if path.is_file() and "pull_request_target" in path.read_text("utf-8")
    )

    assert carriers == []


def test_policy_tracks_repos_that_drifted_to_hosted_minutes() -> None:
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))

    assert policy["trusted_runner_variable"]["name"] == "OMNI_TRUSTED_CI_RUNS_ON_JSON"
    # OMN-16682: the trusted-CI seam was re-flipped to GitHub-hosted runners at
    # org scope and all five repo shadows on 2026-08-27. The policy states the
    # INTENDED value, so it tracks the flip; pinning this assertion to the old
    # self-hosted literal is what kept the hourly audit red on six scopes.
    assert policy["trusted_runner_variable"]["expected_json"] == '["ubuntu-latest"]'
    assert {
        "omnibase_core",
        "omnibase_infra",
        "omniclaude",
        "omnimarket",
    }.issubset(set(policy["repositories"]))


def test_github_variable_audit_allows_repo_to_inherit_org_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["self-hosted","omnibase-ci"]',
                }
            ]
        return []

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["self-hosted","omnibase-ci"]',
        },
        "repositories": ["omnibase_infra"],
    }

    assert module.audit_github_variables(policy) == []


def test_github_variable_audit_rejects_repo_hosted_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["self-hosted","omnibase-ci"]',
                }
            ]
        return [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["ubuntu-latest"]',
            }
        ]

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["self-hosted","omnibase-ci"]',
        },
        "repositories": ["omnibase_core"],
    }

    findings = module.audit_github_variables(policy)

    assert len(findings) == 1
    assert findings[0].scope == "omnibase_core"
    assert "ubuntu-latest" in findings[0].message


def test_github_variable_audit_honors_repository_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-18031: a repo shadow that the policy declares is not drift.

    ``expected_json`` is a single value applied to the org and every repo
    shadow, so before this a deliberately different shadow was indistinguishable
    from silent drift. The interim self-hosted relief flip on omnimarket and
    omnibase_infra is exactly that shape.
    """
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["ubuntu-latest"]',
                }
            ]
        return [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["self-hosted","omnibase-ci"]',
            }
        ]

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "omnimarket": {
                    "expected_json": '["self-hosted","omnibase-ci"]',
                    "revert_when": "interim",
                    "activation_gate": {
                        "sustained_samples": 4,
                        "sustained_min_span_seconds": 3600,
                        "capacity_budget": "measured fan-out leaves headroom",
                        "maintenance_roll_convergence": "roller can drain busy runners",
                        "evidence_companion_fate_isolation": "companion stays hosted",
                        "positive_control_acceptance": "reports file, job, and label",
                    },
                }
            },
        },
        "repositories": ["omnimarket"],
    }

    assert module.audit_github_variables(policy) == []


def test_github_variable_audit_rejects_drift_from_a_repository_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override is a new assertion to hold, not a hole in the audit."""
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["ubuntu-latest"]',
                }
            ]
        return [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["ubuntu-latest"]',
            }
        ]

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "omnimarket": {
                    "expected_json": '["self-hosted","omnibase-ci"]',
                    "revert_when": "interim",
                    "activation_gate": {
                        "sustained_samples": 4,
                        "sustained_min_span_seconds": 3600,
                        "capacity_budget": "measured fan-out leaves headroom",
                        "maintenance_roll_convergence": "roller can drain busy runners",
                        "evidence_companion_fate_isolation": "companion stays hosted",
                        "positive_control_acceptance": "reports file, job, and label",
                    },
                }
            },
        },
        "repositories": ["omnimarket"],
    }

    findings = module.audit_github_variables(policy)

    assert len(findings) == 1
    assert findings[0].scope == "omnimarket"
    assert "self-hosted" in findings[0].message


def test_repository_override_does_not_relax_the_org_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override is repo-scoped: the org value is still judged on expected_json."""
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["self-hosted","omnibase-ci"]',
                }
            ]
        return [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["self-hosted","omnibase-ci"]',
            }
        ]

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "omnimarket": {
                    "expected_json": '["self-hosted","omnibase-ci"]',
                    "revert_when": "interim",
                    "activation_gate": {
                        "sustained_samples": 4,
                        "sustained_min_span_seconds": 3600,
                        "capacity_budget": "measured fan-out leaves headroom",
                        "maintenance_roll_convergence": "roller can drain busy runners",
                        "evidence_companion_fate_isolation": "companion stays hosted",
                        "positive_control_acceptance": "reports file, job, and label",
                    },
                }
            },
        },
        "repositories": ["omnimarket"],
    }

    findings = module.audit_github_variables(policy)

    assert len(findings) == 1
    assert findings[0].scope == "OmniNode-ai"


def test_every_repository_override_carries_a_revert_condition() -> None:
    """A deliberate divergence with no stated end is indistinguishable from drift."""
    module = _load_script()
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    overrides = policy["trusted_runner_variable"].get("repository_overrides", {})

    # Empty is the correct steady state; the assertion is about SHAPE, so it
    # holds whether or not an override happens to be live right now.
    for repo, entry in overrides.items():
        assert repo in policy["repositories"], f"{repo} is not an audited repository"
        assert entry["expected_json"], f"{repo} override has no expected_json"
        module._canonical_json(entry["expected_json"])
        assert entry.get("revert_when"), f"{repo} override has no revert_when"
        assert entry.get("activation_gate"), f"{repo} override has no activation_gate"


def test_repository_override_without_activation_gate_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A future fleet flip needs a measured activation gate, not only a note."""
    module = _load_script()
    monkeypatch.setattr(
        module,
        "_variables",
        lambda args: [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["ubuntu-latest"]',
            }
        ],
    )
    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "onex_change_control": {
                    "expected_json": '["self-hosted","omnibase-ci"]',
                    "revert_when": "until hosted queue drains",
                }
            },
        },
        "repositories": ["onex_change_control"],
    }

    with pytest.raises(ValueError, match="activation_gate"):
        module.audit_github_variables(policy)


def test_repository_override_activation_gate_requires_all_criteria(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sustained samples alone are not enough to authorize a repo shadow flip."""
    module = _load_script()
    monkeypatch.setattr(
        module,
        "_variables",
        lambda args: [
            {
                "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                "value": '["self-hosted","omnibase-ci"]',
            }
        ],
    )
    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "onex_change_control": {
                    "expected_json": '["self-hosted","omnibase-ci"]',
                    "revert_when": "until hosted queue drains",
                    "activation_gate": {
                        "sustained_samples": 4,
                    },
                }
            },
        },
        "repositories": ["onex_change_control"],
    }

    with pytest.raises(ValueError, match="sustained_min_span_seconds"):
        module.audit_github_variables(policy)


# ---------------------------------------------------------------------------
# OMN-18031: a bare hosted pin must be caught whatever YAML shape it is written
# in. The check used to be a regex over raw file text anchored on `runs-on:`
# with the label on the SAME line, so every multi-line spelling of the same
# value walked past it. That is a gate failing open, which reads as compliance.
#
# The evasions below are not hypothetical shapes invented for a test: 69 of the
# 72 runs-on declarations in the onex_change_control workflow tree use a folded
# block scalar, and that repo's sibling gate shipped the same line-oriented
# assumption.
# ---------------------------------------------------------------------------

_EVASIONS = {
    "folded_block_scalar": "name: x\njobs:\n  a:\n    runs-on: >-\n      ubuntu-latest\n",
    "literal_block_scalar": "name: x\njobs:\n  a:\n    runs-on: |-\n      ubuntu-latest\n",
    "multiline_sequence": "name: x\njobs:\n  a:\n    runs-on:\n      - ubuntu-latest\n",
    "same_line": "name: x\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
    "inline_sequence": "name: x\njobs:\n  a:\n    runs-on: [ubuntu-latest]\n",
    "group_labels_mapping": (
        "name: x\njobs:\n  a:\n    runs-on:\n      group: g\n      labels:\n        - ubuntu-latest\n"
    ),
}


@pytest.mark.parametrize("shape", sorted(_EVASIONS))
def test_bare_hosted_pin_is_caught_in_every_yaml_shape(
    tmp_path: Path, shape: str
) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "bad.yml").write_text(_EVASIONS[shape], encoding="utf-8")

    findings = module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path)

    assert [f.scope for f in findings] == [".github/workflows/bad.yml:a"], (
        f"a bare hosted pin written as {shape} was not reported"
    )


def test_legacy_line_regex_missed_the_multiline_shapes() -> None:
    """The positive control for the fix: prove the old matcher really failed.

    Without this, "the new check catches it" is unfalsifiable -- a check that
    was never broken and a check that was fixed look identical once green.
    """
    import re

    legacy = re.compile(
        r"^\s*runs-on:\s*(?:\[)?\s*ubuntu-latest(?![\w-])", re.MULTILINE
    )

    # The shapes the old regex did catch.
    assert legacy.search(_EVASIONS["same_line"])
    assert legacy.search(_EVASIONS["inline_sequence"])

    # The shapes it walked straight past, every one a real hosted pin.
    for shape in ("folded_block_scalar", "literal_block_scalar", "multiline_sequence"):
        assert not legacy.search(_EVASIONS[shape]), (
            f"{shape} is expected to defeat the legacy regex; if this now matches, "
            "the control is stale and the fix needs re-justifying"
        )


def test_selector_expression_is_not_a_bare_pin(tmp_path: Path) -> None:
    """A compliant folded selector must not become a false positive."""
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "ok.yml").write_text(
        "name: x\njobs:\n  a:\n    runs-on: >-\n"
        "      ${{ fromJSON(vars.OMNI_TRUSTED_CI_RUNS_ON_JSON"
        ' || \'["self-hosted","omnibase-ci"]\') }}\n',
        encoding="utf-8",
    )

    assert module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path) == []


def test_allowlisted_path_still_exempts_a_bare_pin(tmp_path: Path) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "ok.yml").write_text(
        _EVASIONS["folded_block_scalar"], encoding="utf-8"
    )
    policy = {
        "hosted_runner_allowlist": [
            {"path": ".github/workflows/ok.yml", "reason": "test"}
        ]
    }

    assert module.audit_local_workflows(policy, tmp_path) == []


def test_job_delegating_with_uses_is_out_of_scope(tmp_path: Path) -> None:
    """The callee owns placement, so a `uses:` job has no runs-on to audit."""
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "ok.yml").write_text(
        "name: x\njobs:\n  a:\n    uses: OmniNode-ai/other/.github/workflows/w.yml@main\n",
        encoding="utf-8",
    )

    assert module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path) == []


def test_unreadable_runs_on_is_a_finding_not_an_empty_pass(tmp_path: Path) -> None:
    """Fail loud on a shape we cannot read.

    An unreadable value that returned no labels would be indistinguishable from
    a compliant job -- the same class of silent pass this whole change exists to
    remove.
    """
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "weird.yml").write_text(
        "name: x\njobs:\n  a:\n    runs-on: 17\n", encoding="utf-8"
    )

    findings = module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path)

    assert [f.scope for f in findings] == [".github/workflows/weird.yml:a"]
    assert "int" in findings[0].message


def test_job_with_neither_runs_on_nor_uses_is_reported(tmp_path: Path) -> None:
    module = _load_script()
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "weird.yml").write_text(
        "name: x\njobs:\n  a:\n    steps:\n      - run: echo hi\n", encoding="utf-8"
    )

    findings = module.audit_local_workflows({"hosted_runner_allowlist": []}, tmp_path)

    assert [f.scope for f in findings] == [".github/workflows/weird.yml:a"]
    assert "neither runs-on nor uses" in findings[0].message


def test_runs_on_labels_reads_each_accepted_shape() -> None:
    module = _load_script()

    assert module.runs_on_labels("ubuntu-latest") == ["ubuntu-latest"]
    assert module.runs_on_labels(["self-hosted", "omnibase-ci"]) == [
        "self-hosted",
        "omnibase-ci",
    ]
    assert module.runs_on_labels({"group": "g", "labels": ["a", "b"]}) == ["a", "b"]
    assert module.runs_on_labels({"group": "g", "labels": "solo"}) == ["solo"]

    for bad in (17, None, {"group": "g", "labels": 3}, ["ok", 5]):
        with pytest.raises(module.UnreadableRunsOnError):
            module.runs_on_labels(bad)


# ---------------------------------------------------------------------------
# OMN-18205: the scoped routing variables, which sit AHEAD of the trusted seam
# ---------------------------------------------------------------------------
#
# These two variables were live for weeks and read by nothing: no rule, no plan
# enumeration, no audit surface. Ten job definitions in this repository resolve
# their runner through the docker one BEFORE the seam is consulted, so a silent
# edit to it moves ten jobs while the seam's own audit reports green.


def _scoped_policy() -> dict[str, object]:
    return {
        "docker_ci_runner_variable": {
            "name": "OMNI_DOCKER_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repositories": ["omnibase_infra"],
            "org_scope": "absent",
        },
        "security_scan_runner_variable": {
            "name": "OMNI_SECURITY_SCAN_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repositories": ["omnibase_infra", "omniclaude"],
            "org_scope": "absent",
        },
        "cloud_canary_runner_variable": {
            "name": "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
            "expected_json": '["self-hosted","omni-cloud-ci"]',
            "repositories": ["omnibase_infra"],
            "org_scope": "absent",
        },
        "repositories": ["omnibase_infra", "omniclaude", "omnimarket"],
    }


def _fake_vars(
    monkeypatch: pytest.MonkeyPatch,
    module: object,
    table: dict[str, list[tuple[str, str]]],
) -> None:
    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        key = args[1]
        return [{"name": n, "value": v} for n, v in table.get(key, [])]

    monkeypatch.setattr(module, "_variables", fake_variables)


def test_scoped_variable_audit_passes_on_the_declared_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The clean case: declared repos carry the value, others carry nothing."""
    module = _load_script()
    _fake_vars(
        monkeypatch,
        module,
        {
            "OmniNode-ai": [],
            "OmniNode-ai/omnibase_infra": [
                ("OMNI_DOCKER_CI_RUNS_ON_JSON", '["ubuntu-latest"]'),
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]'),
                (
                    "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
                    '["self-hosted","omni-cloud-ci"]',
                ),
            ],
            "OmniNode-ai/omniclaude": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]')
            ],
            "OmniNode-ai/omnimarket": [],
        },
    )
    assert module.audit_scoped_variables(_scoped_policy()) == []


def test_scoped_variable_audit_catches_an_undeclared_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The finding that matters, and the reason this pass exists.

    A shadow APPEARING on a repository that declares none is the invisible edit:
    nothing else in the estate would ever mention it, and it governs placement
    ahead of the seam. This is the positive control for the clean case above --
    an audit that can only ever pass is indistinguishable from one that is not
    running.
    """
    module = _load_script()
    _fake_vars(
        monkeypatch,
        module,
        {
            "OmniNode-ai": [],
            "OmniNode-ai/omnibase_infra": [
                ("OMNI_DOCKER_CI_RUNS_ON_JSON", '["ubuntu-latest"]'),
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]'),
                (
                    "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
                    '["self-hosted","omni-cloud-ci"]',
                ),
            ],
            "OmniNode-ai/omniclaude": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]')
            ],
            "OmniNode-ai/omnimarket": [
                ("OMNI_DOCKER_CI_RUNS_ON_JSON", '["self-hosted","omnibase-ci"]')
            ],
        },
    )
    findings = module.audit_scoped_variables(_scoped_policy())
    assert len(findings) == 1, findings
    assert findings[0].scope == "omnimarket"
    assert "declares no scope" in findings[0].message


def test_scoped_variable_audit_catches_drift_in_a_declared_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    _fake_vars(
        monkeypatch,
        module,
        {
            "OmniNode-ai": [],
            "OmniNode-ai/omnibase_infra": [
                ("OMNI_DOCKER_CI_RUNS_ON_JSON", '["self-hosted","omnibase-ci"]'),
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]'),
                (
                    "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
                    '["self-hosted","omni-cloud-ci"]',
                ),
            ],
            "OmniNode-ai/omniclaude": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]')
            ],
            "OmniNode-ai/omnimarket": [],
        },
    )
    findings = module.audit_scoped_variables(_scoped_policy())
    assert len(findings) == 1, findings
    assert findings[0].scope == "omnibase_infra"
    assert "drifted" in findings[0].message


def test_scoped_variable_audit_catches_a_missing_declared_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A declared scope with no shadow falls through to the seam silently."""
    module = _load_script()
    _fake_vars(
        monkeypatch,
        module,
        {
            "OmniNode-ai": [],
            "OmniNode-ai/omnibase_infra": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]'),
                (
                    "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
                    '["self-hosted","omni-cloud-ci"]',
                ),
            ],
            "OmniNode-ai/omniclaude": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]')
            ],
            "OmniNode-ai/omnimarket": [],
        },
    )
    findings = module.audit_scoped_variables(_scoped_policy())
    assert len(findings) == 1, findings
    assert "no shadow exists" in findings[0].message


def test_scoped_variable_audit_catches_an_org_level_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An org value for a scoped variable would govern every repository."""
    module = _load_script()
    _fake_vars(
        monkeypatch,
        module,
        {
            "OmniNode-ai": [("OMNI_DOCKER_CI_RUNS_ON_JSON", '["ubuntu-latest"]')],
            "OmniNode-ai/omnibase_infra": [
                ("OMNI_DOCKER_CI_RUNS_ON_JSON", '["ubuntu-latest"]'),
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]'),
                (
                    "OMNI_CLOUD_CANARY_RUNS_ON_JSON",
                    '["self-hosted","omni-cloud-ci"]',
                ),
            ],
            "OmniNode-ai/omniclaude": [
                ("OMNI_SECURITY_SCAN_RUNS_ON_JSON", '["ubuntu-latest"]')
            ],
            "OmniNode-ai/omnimarket": [],
        },
    )
    findings = module.audit_scoped_variables(_scoped_policy())
    assert len(findings) == 1, findings
    assert findings[0].scope == "OmniNode-ai"
    assert "org_scope: absent" in findings[0].message


def test_removing_a_scoped_declaration_is_itself_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting the declaration must not silently stop auditing a live variable.

    Without this, the cheapest way to make a drift finding go away would be to
    delete the declaration that produced it.
    """
    module = _load_script()
    _fake_vars(monkeypatch, module, {"OmniNode-ai": []})
    policy = _scoped_policy()
    del policy["docker_ci_runner_variable"]
    findings = module.audit_scoped_variables(policy)
    assert any("is missing from the policy file" in f.message for f in findings)


def test_the_live_policy_declares_every_scoped_variable() -> None:
    """The shipped policy file must carry every declaration, machine-readable."""
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    for key in (
        "docker_ci_runner_variable",
        "security_scan_runner_variable",
        "cloud_canary_runner_variable",
    ):
        declaration = policy[key]
        assert declaration["org_scope"] == "absent"
        assert isinstance(declaration["repositories"], list)
        assert declaration["repositories"]
        for repo in declaration["repositories"]:
            assert repo in policy["repositories"], (
                f"{key} names {repo}, which the audit never reads"
            )


# ---------------------------------------------------------------------------
# OMN-18205: withdrawn claims must not come back
# ---------------------------------------------------------------------------


def test_the_policy_does_not_assert_the_withdrawn_exclusion_claims() -> None:
    """Two claims in this file were measurably false and are withdrawn.

    Both said, in different words, that the customer-path boundary gate cannot
    run on the self-hosted fleet: that it "needs a hosted class of its own", and
    that flipping either repository shadow "re-runs the 2026-09-07 harm
    verbatim". The runner-topology defect behind both was fixed in #3286, merged
    2026-09-07T15:03:14Z -- two hours and six minutes AFTER the shadow reverted
    to hosted at 12:57:48Z -- so the five-of-five failure A/B those sentences
    rest on is pre-fix by construction, and the gate has since run green on a
    named fleet runner in both repositories.

    This test exists because the file is the asserted-intent surface every
    future flip lane reads, and a stale exclusion reason there gets cited as
    current. That is precisely how the pre-fix A/B blocked two already-fixed
    repositories for four days. The measured A/B itself is deliberately NOT
    pinned here -- it is accurate history and should survive; what must not come
    back is the forward-looking claim attached to it.
    """
    text = POLICY.read_text(encoding="utf-8")
    withdrawn = (
        "needs a hosted class of its own",
        "re-runs the 2026-09-07 harm verbatim",
    )
    present = [claim for claim in withdrawn if claim in text]
    assert not present, (
        "config/runner_routing_policy.yaml asserts a withdrawn claim: "
        f"{present}. The boundary gate has been proven green on a fleet runner; "
        "if it regresses, record the new evidence rather than restoring the old "
        "sentence."
    )


# ---------------------------------------------------------------------------
# OMN-18291: the cloud canary variable
# ---------------------------------------------------------------------------


def test_every_scoped_key_in_the_script_is_declared_in_the_shipped_policy() -> None:
    """The two lists must not drift apart, in either direction.

    A key in the script with no declaration makes every audit run emit a
    "missing from the policy file" finding. A declaration with no key in the
    script is worse and silent: the variable looks audited to anyone reading
    the policy file and is read by nothing.
    """
    import yaml

    module = _load_script()
    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))

    for key in module.SCOPED_VARIABLE_KEYS:
        assert key in policy, f"{key} is audited by the script and declared nowhere"

    declared = {
        key
        for key, value in policy.items()
        if isinstance(value, dict) and "org_scope" in value
    }
    assert declared == set(module.SCOPED_VARIABLE_KEYS), (
        "a scoped declaration exists that the script never reads, so it is "
        "documentation rather than an audit"
    )


def test_the_cloud_canary_variable_points_at_the_cloud_fleet_label() -> None:
    """It is the only routing value in the estate that names the cloud fleet.

    Asserted rather than assumed because the label is what makes this a routing
    change AT ALL: the same variable holding a hosted or lab value would read as
    a live canary in every surface while routing nothing.
    """
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    declaration = policy["cloud_canary_runner_variable"]

    assert declaration["name"] == "OMNI_CLOUD_CANARY_RUNS_ON_JSON"
    assert json.loads(declaration["expected_json"]) == [
        "self-hosted",
        "omni-cloud-ci",
    ]
    assert declaration["repositories"] == ["omnibase_infra"]
    assert declaration["org_scope"] == "absent", (
        "an organization-level value would point EVERY repository's canary job "
        "class at a fleet whose maximum is four instances"
    )
    assert declaration["revert_when"].strip()


def test_the_acl_proof_job_never_reads_the_cloud_canary_variable() -> None:
    """OMN-22665: the one job class the canary governed is routed hosted again.

    The canary pointed ``rebuilt-postgres16-proof`` at the scale-to-zero cloud
    fleet. From 2026-11-05T03:51Z no runner carrying the fleet label
    registered, and every run's job sat queued; the policy's own revert
    condition names exactly that observation. Read from the PARSED runs-on, so
    a mention of the variable in a comment cannot satisfy it.
    """
    import yaml

    workflow = yaml.safe_load(
        (
            REPO_ROOT / ".github" / "workflows" / "application-acl-postgres16-proof.yml"
        ).read_text(encoding="utf-8")
    )
    runs_on = workflow["jobs"]["rebuilt-postgres16-proof"]["runs-on"]

    assert "OMNI_CLOUD_CANARY_RUNS_ON_JSON" not in runs_on
    assert "omni-cloud-ci" not in runs_on

    # The hosted fallbacks stay in their order, and the fork branch still comes
    # first: this repository is public and a fork pull request must never reach
    # a self-hosted runner of any kind.
    fork = runs_on.index("OMNI_PUBLIC_PR_RUNS_ON_JSON")
    docker = runs_on.index("OMNI_DOCKER_CI_RUNS_ON_JSON")
    trusted = runs_on.index("OMNI_TRUSTED_CI_RUNS_ON_JSON")
    assert fork < docker < trusted


def test_the_acl_proof_workflow_asks_no_cloud_fleet_for_capacity() -> None:
    """A capacity request for a fleet nothing routes to is a job that cannot help.

    The request job reported success on every run while nothing registered, so
    it hid the cause from anyone reading the run's first job. No job in the
    workflow may name the cloud fleet's scaler or its role variable, and the
    proof job carries no ``needs`` on a requester.
    """
    import yaml

    text = (
        REPO_ROOT / ".github" / "workflows" / "application-acl-postgres16-proof.yml"
    ).read_text(encoding="utf-8")
    for token in (
        "omninode-ci-runner-scaler",
        "AWS_CI_RUNNER_SCALER_ROLE_NAME",
        "request-cloud-capacity",
        "id-token",
    ):
        assert token not in text, f"{token} is back in the ACL proof workflow"

    workflow = yaml.safe_load(text)
    assert set(workflow["jobs"]) == {"rebuilt-postgres16-proof"}
    assert "needs" not in workflow["jobs"]["rebuilt-postgres16-proof"]


def test_the_acl_proof_file_holds_no_bare_hosted_pin_allowlist_entry() -> None:
    """The workflow has no literal hosted pin left, so its allowlist row is stale."""
    import yaml

    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    paths = {entry["path"] for entry in policy["hosted_runner_allowlist"]}
    assert ".github/workflows/application-acl-postgres16-proof.yml" not in paths


@pytest.mark.parametrize(
    ("workflow", "job", "uses_docker_seam"),
    [
        ("application-acl-postgres16-proof.yml", "rebuilt-postgres16-proof", True),
        ("deploy-agent-tests.yml", "deploy-agent-tests", False),
        ("legacy-rds-fixture-proof.yml", "fixture-proof", True),
    ],
)
def test_public_ci_proofs_use_a_hosted_runner(
    workflow: str, job: str, uses_docker_seam: bool
) -> None:
    """Public runs use GitHub-hosted compute while private callers keep their routing."""
    import yaml

    path = REPO_ROOT / ".github" / "workflows" / workflow
    runs_on = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["runs-on"]
    hosted = "'[\"ubuntu-latest\"]'"
    docker = "vars.OMNI_DOCKER_CI_RUNS_ON_JSON || " if uses_docker_seam else ""
    expected = (
        "${{ github.event.repository.private && ( "
        "(github.event_name == 'pull_request' && "
        "github.event.pull_request.head.repo.full_name != github.repository) "
        f"&& fromJSON(vars.OMNI_PUBLIC_PR_RUNS_ON_JSON || {hosted}) "
        f"|| fromJSON({docker}vars.OMNI_TRUSTED_CI_RUNS_ON_JSON || {hosted})"
        f" ) || fromJSON({hosted}) }}}}"
    )
    assert " ".join(runs_on.split()) == expected


def test_public_pr_runner_variable_drift_is_reported_at_org_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-16684: audit_github_variables must also audit the public-PR variable.

    Before the fix, ``audit_github_variables`` reads only
    ``policy["trusted_runner_variable"]`` and never looks at
    ``public_pr_runner_variable`` at all, so a drifted org-level value -- the
    exact OMN-16683 shape, where fork PRs routed onto the self-hosted fleet for
    seven weeks -- produces zero findings and the audit reports green.
    """
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {
                    "name": "OMNI_PUBLIC_PR_RUNS_ON_JSON",
                    "value": '["self-hosted","Linux","X64","omnibase-ci"]',
                },
                {
                    "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
                    "value": '["ubuntu-latest"]',
                },
            ]
        return [
            {"name": "OMNI_TRUSTED_CI_RUNS_ON_JSON", "value": '["ubuntu-latest"]'},
        ]

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
        },
        "public_pr_runner_variable": {
            "name": "OMNI_PUBLIC_PR_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
        },
        "repositories": ["omnibase_infra"],
    }

    findings = module.audit_github_variables(policy)

    assert any(
        f.scope == "OmniNode-ai" and "OMNI_PUBLIC_PR_RUNS_ON_JSON" in f.message
        for f in findings
    ), findings


def test_public_pr_runner_variable_drift_is_reported_at_undeclared_repo_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-18365 AC4 falsifier.

    Sets the public-PR variable on a repository the policy declares should not
    carry it (no ``repository_overrides`` entry for the public-PR variable
    exists anywhere in the live policy) and asserts the audit returns a finding
    naming that scope.
    """
    module = _load_script()

    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {"name": "OMNI_PUBLIC_PR_RUNS_ON_JSON", "value": '["ubuntu-latest"]'},
            ]
        if args == ["--repo", "OmniNode-ai/omnibase_core"]:
            return [
                {
                    "name": "OMNI_PUBLIC_PR_RUNS_ON_JSON",
                    "value": '["self-hosted","omnibase-ci"]',
                },
            ]
        return []

    monkeypatch.setattr(module, "_variables", fake_variables)

    policy = {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
        },
        "public_pr_runner_variable": {
            "name": "OMNI_PUBLIC_PR_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
        },
        "repositories": ["omnibase_core"],
    }

    findings = module.audit_github_variables(policy)

    assert any(
        f.scope == "omnibase_core" and "self-hosted" in f.message for f in findings
    ), findings


_FLEET = '["self-hosted","omnibase-ci"]'


def _private_fleet_shadow_policy() -> dict[str, Any]:
    gate = dict.fromkeys(
        (
            "sustained_samples",
            "sustained_min_span_seconds",
            "capacity_budget",
            "maintenance_roll_convergence",
            "evidence_companion_fate_isolation",
            "positive_control_acceptance",
        ),
        "x",
    )
    return {
        "trusted_runner_variable": {
            "name": "OMNI_TRUSTED_CI_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
            "repository_overrides": {
                "repo_a": {
                    "expected_json": _FLEET,
                    "revert_when": "when repo_a is public",
                    "activation_gate": gate,
                },
            },
        },
        "public_pr_runner_variable": {
            "name": "OMNI_PUBLIC_PR_RUNS_ON_JSON",
            "expected_json": '["ubuntu-latest"]',
        },
        "repositories": ["repo_a", "repo_b"],
    }


def _patch_private_fleet_shadow(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    shadows: dict[str, str],
    private: dict[str, bool],
) -> list[int]:
    def fake_variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {"name": "OMNI_TRUSTED_CI_RUNS_ON_JSON", "value": '["ubuntu-latest"]'},
                {"name": "OMNI_PUBLIC_PR_RUNS_ON_JSON", "value": '["ubuntu-latest"]'},
            ]
        repo = args[1].removeprefix("OmniNode-ai/")
        values = []
        if repo in shadows:
            values.append(
                {"name": "OMNI_PUBLIC_PR_RUNS_ON_JSON", "value": shadows[repo]}
            )
        if repo == "repo_a":
            values.append({"name": "OMNI_TRUSTED_CI_RUNS_ON_JSON", "value": _FLEET})
        return values

    reads: list[int] = []

    def fake_visibility() -> list[tuple[str, bool]]:
        reads.append(1)
        return list(private.items())

    monkeypatch.setattr(module, "_variables", fake_variables)
    monkeypatch.setattr(module, "_live_repository_visibility", fake_visibility)
    return reads


def test_private_repo_public_pr_shadow_on_its_trusted_fleet_is_not_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-20413 positive control: a private repository's public-PR shadow that
    equals its declared trusted fleet value is the private-repo placement
    (RULING 2026-10-16T07:07:09Z), not drift. Before the fix this is the
    '... drifted to ...; expected ...' finding that failed every pull request.
    """
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_a": _FLEET}, {"repo_a": True, "repo_b": False}
    )

    findings = module.audit_github_variables(_private_fleet_shadow_policy())

    assert findings == []
    assert reads == [1]


def test_public_repo_public_pr_shadow_on_the_fleet_is_still_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-20413: the same value in a PUBLIC repository is the OMN-16683 shape
    (fork pull requests on the self-hosted fleet) and stays a finding."""
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_a": _FLEET}, {"repo_a": False, "repo_b": False}
    )

    findings = module.audit_github_variables(_private_fleet_shadow_policy())

    assert [f.scope for f in findings] == ["repo_a"], findings
    assert "OMNI_PUBLIC_PR_RUNS_ON_JSON drifted" in findings[0].message
    assert reads == [1]


def test_private_repo_public_pr_shadow_off_its_trusted_value_is_still_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-20413: only the repository's own declared fleet value is accepted."""
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch,
        module,
        {"repo_a": '["self-hosted","omnibase-ci-mq"]'},
        {"repo_a": True, "repo_b": True},
    )

    findings = module.audit_github_variables(_private_fleet_shadow_policy())

    assert [f.scope for f in findings] == ["repo_a"], findings
    assert reads == []


def test_private_repo_without_a_trusted_override_keeps_public_pr_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-20413: a private repository with no declared trusted fleet value has
    nothing to match, so its public-PR shadow is drift and no visibility is read."""
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_b": _FLEET}, {"repo_a": True, "repo_b": True}
    )

    findings = module.audit_github_variables(_private_fleet_shadow_policy())

    assert [f.scope for f in findings] == ["repo_b"], findings
    assert reads == []


@pytest.mark.parametrize("repositories", [["repo_a", "repo_b"], ["repo_b", "repo_a"]])
def test_public_pr_shadow_visibility_is_cached_per_audit_not_between_audits(
    monkeypatch: pytest.MonkeyPatch, repositories: list[str]
) -> None:
    module = _load_script()
    policy = _private_fleet_shadow_policy()
    policy["repositories"] = repositories
    overrides = policy["trusted_runner_variable"]["repository_overrides"]
    overrides["repo_b"] = dict(overrides["repo_a"])
    private = {"repo_a": True, "repo_b": True}
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, dict.fromkeys(repositories, _FLEET), private
    )
    variables = module._variables

    def with_second_trusted_shadow(args: list[str]) -> list[dict[str, str]]:
        values = variables(args)
        if args == ["--repo", "OmniNode-ai/repo_b"]:
            values.append({"name": "OMNI_TRUSTED_CI_RUNS_ON_JSON", "value": _FLEET})
        return values

    monkeypatch.setattr(module, "_variables", with_second_trusted_shadow)
    assert module.audit_github_variables(policy) == []
    assert reads == [1]

    private["repo_a"] = False
    findings = module.audit_github_variables(policy)
    assert [f.scope for f in findings] == ["repo_a"], findings
    assert "OMNI_PUBLIC_PR_RUNS_ON_JSON drifted" in findings[0].message
    assert reads == [1, 1]


def test_public_pr_shadow_acceptance_uses_policy_not_live_trusted_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_a": _FLEET}, {"repo_a": True}
    )
    variables = module._variables

    def drifted_trusted_shadow(args: list[str]) -> list[dict[str, str]]:
        return [
            {**value, "value": '["ubuntu-latest"]'}
            if value["name"] == "OMNI_TRUSTED_CI_RUNS_ON_JSON"
            else value
            for value in variables(args)
        ]

    monkeypatch.setattr(module, "_variables", drifted_trusted_shadow)
    findings = module.audit_github_variables(_private_fleet_shadow_policy())
    assert [f.scope for f in findings] == ["repo_a"], findings
    assert "OMNI_TRUSTED_CI_RUNS_ON_JSON drifted" in findings[0].message
    assert reads == [1]


def test_public_pr_shadow_invalid_json_is_drift_without_visibility_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    reads = _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_a": "{"}, {"repo_a": True}
    )
    findings = module.audit_github_variables(_private_fleet_shadow_policy())
    assert [f.scope for f in findings] == ["repo_a"], findings
    assert "OMNI_PUBLIC_PR_RUNS_ON_JSON is not valid JSON" in findings[0].message
    assert reads == []


@pytest.mark.parametrize("error_name", ["GitHubReadError", "GitHubRateLimitError"])
def test_public_pr_shadow_visibility_failure_propagates(
    monkeypatch: pytest.MonkeyPatch, error_name: str
) -> None:
    module = _load_script()
    _patch_private_fleet_shadow(
        monkeypatch, module, {"repo_a": _FLEET}, {"repo_a": True}
    )
    error = getattr(module, error_name)("visibility unavailable")

    def unreadable() -> list[tuple[str, bool]]:
        raise error

    monkeypatch.setattr(module, "_live_repository_visibility", unreadable)
    with pytest.raises(type(error), match="visibility unavailable") as raised:
        module.audit_github_variables(_private_fleet_shadow_policy())
    assert raised.value is error


RUNNER_ROUTING_AUDIT_WORKFLOW = (
    REPO_ROOT / ".github" / "workflows" / "runner-routing-audit.yml"
)


def test_second_audit_step_is_not_masked_by_the_first_steps_failure() -> None:
    """OMN-16727: a finding in the local-workflows step must not hide the
    github-vars step.

    ``runner-routing-audit.yml`` runs the two passes as separate ``run:``
    steps. GitHub Actions skips a step whose ``if:`` does not call
    ``always()``/``failure()``/``cancelled()`` once any earlier step fails --
    the default condition is implicitly ANDed with ``success()``. During the
    2026-08-26/27 re-flip, stale policy drift failed the first step and the
    second (the ``OMN-16683`` fork-isolation surface) never ran at all.

    The live pass must run after a local failure. Both passes retain their
    failure status; always() supplies the ordering without error tolerance.
    """
    import yaml

    text = RUNNER_ROUTING_AUDIT_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    steps = workflow["jobs"]["audit"]["steps"]

    local_step = next(
        s for s in steps if s.get("name") == "Audit local workflow routing"
    )
    github_vars_step = next(
        s for s in steps if s.get("name") == "Audit GitHub runner variables"
    )

    assert not local_step.get("continue-on-error", False)
    assert not github_vars_step.get("continue-on-error", False)
    assert "always()" in str(github_vars_step.get("if", "")), (
        "the github-vars step's condition must include always() or a first-"
        "step failure skips it (the implicit success() default)"
    )

    combine_steps = [
        s
        for s in steps
        if "always()" in str(s.get("if", ""))
        and ("outcome" in str(s.get("run", "")) or "outcome" in json.dumps(s))
    ]
    assert combine_steps, (
        "no step evaluates both step outcomes and fails the job once; without "
        "it a per-step green checkmark can still hide a finding"
    )


def test_pr_and_scheduled_audit_execute_the_same_live_assertions() -> None:
    """A PR may not report clean by omitting the pass that finds live drift."""
    import yaml

    workflow = yaml.safe_load(RUNNER_ROUTING_AUDIT_WORKFLOW.read_text())
    steps = workflow["jobs"]["audit"]["steps"]
    live = next(s for s in steps if s.get("id") == "github_vars")
    assert live["if"] == "always()"
    assert (
        live["run"]
        .rstrip()
        .endswith("uv run python scripts/audit-runner-routing.py --github-vars")
    )
    assert 'if [ -z "${RUNNER_AUDIT_ORG_TOKEN:-}" ]' in live["run"]
    combined = next(s for s in steps if "combined" in s.get("name", ""))
    # Missing/skipped/error outcomes are not a clean evaluation either.
    assert 'steps.local_workflows.outcome }}" != "success"' in combined["run"]
    assert 'steps.github_vars.outcome }}" != "success"' in combined["run"]
    assert workflow["concurrency"]["group"].startswith("runner-routing-audit-")


def test_runner_audit_is_reused_inside_required_ci_and_precommit() -> None:
    import yaml

    workflow = yaml.safe_load(RUNNER_ROUTING_AUDIT_WORKFLOW.read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert "workflow_call" in triggers
    ci = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    caller = ci["jobs"]["runner-routing-audit"]
    assert caller["uses"] == "./.github/workflows/runner-routing-audit.yml"
    # The draft rule's condition is the only one it carries (OMN-26815).
    assert caller["if"] == "${{ !github.event.pull_request.draft }}"
    assert "needs" not in caller
    gate_path = REPO_ROOT / "scripts/ci/ci_summary_gate.py"
    spec = importlib.util.spec_from_file_location("runner_audit_summary", gate_path)
    assert spec and spec.loader
    summary = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = summary
    spec.loader.exec_module(summary)
    name = "runner-routing-audit / Runner Routing Audit"
    assert name in summary.STRICT_GATE_JOBS
    other_jobs = [
        {"name": n, "status": "completed", "conclusion": "success"}
        for n in summary.GATE_JOBS
        if n != name
    ]
    for conclusion in ("failure", "skipped", "cancelled"):
        result, report = summary.evaluate(
            [
                *other_jobs,
                {"name": name, "status": "completed", "conclusion": conclusion},
            ]
        )
        assert result != 0 and name in report
    result, report = summary.evaluate(other_jobs)
    assert result != 0 and name in report
    result, report = summary.evaluate(
        [*other_jobs, {"name": name, "status": "completed", "conclusion": "success"}]
    )
    assert result == 0, report
    hooks = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    hook = next(
        h
        for r in hooks["repos"]
        for h in r["hooks"]
        if h["id"] == "runner-routing-audit"
    )
    assert "tests/ci/test_runner_routing_audit.py" in hook["entry"]
    assert hook["pass_filenames"] is False


@pytest.mark.parametrize(
    ("workflow", "conclusion", "expected_alerts", "listed"),
    [
        (".github/workflows/runner-routing-audit.yml", "failure", 1, True),
        (".github/workflows/runner-routing-audit.yml", "success", 0, True),
        (".github/workflows/dlq-depth-monitor.yml", "failure", 0, True),
        (".github/workflows/runner-routing-audit.yml", "failure", 1, False),
    ],
)
def test_scheduled_routing_audit_reaches_existing_host_reporter(
    monkeypatch: pytest.MonkeyPatch,
    workflow: str,
    conclusion: str,
    expected_alerts: int,
    listed: bool,
) -> None:
    """Exercise the deployed reader-to-host-reporter path without sending chat."""
    import argparse

    path = REPO_ROOT / "scripts/ci/nonrequired_check_failure_rate.py"
    spec = importlib.util.spec_from_file_location("runner_audit_alerter", path)
    assert spec and spec.loader
    alerter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = alerter
    spec.loader.exec_module(alerter)
    policy = alerter.load_policy(POLICY)
    assert "omnibase_infra" in policy["fleet_repos"]
    assert "omnibase_infra" not in policy["scheduled_actions_repos"]
    monkeypatch.setattr(
        alerter,
        "active_workflows",
        lambda *_: (
            [{"id": 1, "path": workflow}]
            + (
                [{"id": 2, "path": ".github/workflows/runner-routing-audit.yml"}]
                if workflow != ".github/workflows/runner-routing-audit.yml"
                else []
            )
        )
        if listed
        else [],
    )
    reads = []

    def workflow_metadata(path, _token):
        reads.append(path)
        return {"id": 1, "path": workflow, "state": "active"}

    monkeypatch.setattr(alerter, "_gh_object", workflow_metadata)
    run_url = "https://github.com/OmniNode-ai/omnibase_infra/actions/runs/1"
    monkeypatch.setattr(
        alerter,
        "scheduled_runs_for_workflow",
        lambda _slug, workflow_id, *_: [
            {
                "conclusion": conclusion if workflow_id == 1 else "success",
                "created_at": "2026-10-08T02:00:00Z",
                "html_url": run_url,
            }
        ]
        + [{"conclusion": "success", "created_at": "2026-10-07T02:00:00Z"}] * 19,
    )
    alerts: list = []
    report = {"repos": {}}
    alerter._evaluate_one_repo(
        args=argparse.Namespace(),
        repo="omnibase_infra",
        check_runs=False,
        scheduled=True,
        slug="OmniNode-ai/omnibase_infra",
        token=None,
        threshold=3,
        umbrella={},
        scheduled_threshold_pct=policy["scheduled_failure_threshold_pct"],
        scheduled_window_days=policy["scheduled_window_days"],
        scheduled_since="2026-10-01",
        all_alerts=[],
        all_scheduled_alerts=alerts,
        report=report,
        scheduled_workflow_thresholds=policy.get("scheduled_workflow_thresholds", {}),
    )
    assert len(alerts) == expected_alerts
    assert reads == (
        []
        if listed
        else [
            "repos/OmniNode-ai/omnibase_infra/actions/workflows/runner-routing-audit.yml"
        ]
    )
    if not alerts:
        assert (
            report["repos"]["OmniNode-ai/omnibase_infra"]["scheduled"]["alerts"] == []
        )
        return
    assert alerts[0].last_failure_url == run_url
    probe_path = REPO_ROOT / "scripts/omninode-fleet-failure-probe.py"
    probe_spec = importlib.util.spec_from_file_location(
        "runner_audit_fleet_probe", probe_path
    )
    assert probe_spec and probe_spec.loader
    probe = importlib.util.module_from_spec(probe_spec)
    sys.modules[probe_spec.name] = probe
    probe_spec.loader.exec_module(probe)
    rows, heartbeat = probe._rows_from_report(report, policy["failure_threshold"])
    assert len(rows) == 1
    assert rows[0]["status"] == "WARNING"
    assert rows[0]["key"] == "sched/omnibase_infra/runner-routing-audit.yml"
    assert run_url in rows[0]["detail"]
    assert "1 above threshold" in heartbeat


@pytest.mark.parametrize(
    "thresholds",
    [
        [],
        {"outside-fleet": {".github/workflows/runner-routing-audit.yml": 0}},
        {"omnibase_infra": {}},
        {"omnibase_infra": {"not-a-workflow": 0}},
        {"omnibase_infra": {".github/workflows/runner-routing-audit.yml": 11}},
        {"omnibase_infra": {".github/workflows/runner-routing-audit.yml": -1}},
        {"omnibase_infra": {".github/workflows/runner-routing-audit.yml": True}},
        {
            "omnibase_infra": {
                ".github/workflows/runner-routing-audit.yml": float("nan")
            }
        },
    ],
)
def test_scheduled_workflow_thresholds_cannot_relax_or_escape_fleet_policy(
    tmp_path: Path,
    thresholds: object,
) -> None:
    import yaml

    path = REPO_ROOT / "scripts/ci/nonrequired_check_failure_rate.py"
    spec = importlib.util.spec_from_file_location("runner_audit_threshold_policy", path)
    assert spec and spec.loader
    alerter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = alerter
    spec.loader.exec_module(alerter)
    policy = yaml.safe_load(POLICY.read_text())
    policy["route"]["nonrequired_check_alert"]["scheduled_workflow_thresholds"] = (
        thresholds
    )
    fixture = tmp_path / "policy.yaml"
    fixture.write_text(yaml.safe_dump(policy))
    with pytest.raises(ValueError, match="scheduled_workflow_thresholds"):
        alerter.load_policy(fixture)


def test_repository_universe_derived_from_live_visibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-18365 AC3 falsifier.

    A fixture private repository carrying one hosted-labelled job on its
    default branch must produce a finding naming that job; a fixture where
    every repository routes onto the fleet must exit clean. The universe of
    repositories to check comes from a live-visibility callable, not from the
    hand-curated ``repositories:`` list in the policy file.
    """
    module = _load_script()

    def fake_visibility(org: str) -> list[tuple[str, bool]]:
        return [("private-repo-with-hosted-job", True), ("public-repo", False)]

    def fake_workflows(repo_name: str) -> dict[str, str]:
        if repo_name == "private-repo-with-hosted-job":
            return {
                ".github/workflows/ci.yml": (
                    "name: ci\njobs:\n  build:\n    runs-on: ubuntu-latest\n"
                )
            }
        if repo_name == "public-repo":
            return {
                ".github/workflows/ci.yml": (
                    "name: ci\njobs:\n  build:\n    runs-on: ubuntu-latest\n"
                )
            }
        return {}

    findings = module.audit_private_repo_hosted_placement(
        visibility_fn=fake_visibility,
        workflow_fetch_fn=fake_workflows,
    )

    assert any(
        "private-repo-with-hosted-job" in f.scope and "build" in f.scope
        for f in findings
    ), findings
    assert not any("public-repo" in f.scope for f in findings), findings

    def fake_workflows_all_fleet(repo_name: str) -> dict[str, str]:
        return {
            ".github/workflows/ci.yml": (
                "name: ci\njobs:\n  build:\n"
                '    runs-on: ["self-hosted", "omnibase-ci"]\n'
            )
        }

    clean_findings = module.audit_private_repo_hosted_placement(
        visibility_fn=fake_visibility,
        workflow_fetch_fn=fake_workflows_all_fleet,
    )
    assert clean_findings == []


class _GhResult:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


@pytest.mark.parametrize(
    "body",
    [
        "",
        "null",
        "{}",
        "[]",
        "[{}]",
        "[[{}]]",
        '[[{"name":"private","private":false}]]',
    ],
)
def test_unread_repository_inventory_is_never_empty_clean(monkeypatch, body) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "_run_gh", lambda args, timeout=20: _GhResult(body))
    with pytest.raises(module.GitHubReadError, match="RUNNER_AUDIT_RESPONSE"):
        module._live_repository_visibility()


def test_workflow_texts_batch_empty_input_needs_no_reads(monkeypatch) -> None:
    module = _load_script()
    monkeypatch.setattr(
        module,
        "_default_branch_workflow_texts",
        lambda *args: pytest.fail("unexpected read"),
    )
    assert module._default_branch_workflow_texts_batch([]) == {}


def test_every_private_repository_still_gets_a_default_branch_read(monkeypatch) -> None:
    module = _load_script()
    names = [f"private-{i}" for i in range(45)]
    calls = []

    def read(name, org):
        calls.append((name, org))
        return {".github/workflows/ci.yml": f"name: {name}"}

    monkeypatch.setattr(module, "_default_branch_workflow_texts", read)
    result = module._default_branch_workflow_texts_batch(names, "fixture-org")
    assert calls == [(name, "fixture-org") for name in names]
    assert list(result) == names


def test_git_workflow_gateway_refusal_does_not_read_clean(monkeypatch) -> None:
    module = _load_script()
    monkeypatch.setattr(
        module.subprocess, "run", lambda *args, **kwargs: _GhResult("", 1, "HTTP 503")
    )
    with pytest.raises(module.GitHubReadError, match="Git workflow read"):
        module._default_branch_workflow_texts("refused")


@pytest.mark.parametrize(
    "error",
    [
        OSError("fixture transport unavailable"),
        subprocess.TimeoutExpired("gh", 20),
    ],
)
def test_gh_transport_failures_are_named(monkeypatch, error) -> None:
    module = _load_script()

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(module.GitHubReadError, match="RUNNER_AUDIT_TRANSPORT"):
        module._run_gh(["api", "orgs/fixture/repos"])


def test_private_hosted_placement_batch_fetcher_injection() -> None:
    module = _load_script()
    calls: list[tuple[list[str], str]] = []

    def fake_batch(repo_names: list[str], org: str) -> dict[str, dict[str, str]]:
        calls.append((repo_names, org))
        return {
            name: {
                ".github/workflows/ci.yml": "jobs:\n  build:\n    runs-on: ubuntu-latest\n"
            }
            for name in reversed(repo_names)
        }

    findings = module.audit_private_repo_hosted_placement(
        visibility_fn=lambda org: [
            ("private-two", True),
            ("public", False),
            ("private-one", True),
        ],
        org="another-org",
        workflow_batch_fetch_fn=fake_batch,
    )

    assert calls == [(["private-two", "private-one"], "another-org")]
    assert [finding.scope for finding in findings] == [
        "private-two:.github/workflows/ci.yml:build",
        "private-one:.github/workflows/ci.yml:build",
    ]


def test_each_variable_list_is_read_once_per_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-20864: the seam audit and the scoped audit share one read per list."""
    module = _load_script()
    calls: list[list[str]] = []

    def fake_run_gh(args: list[str], timeout: int = 20) -> _GhResult:
        calls.append(args)
        return _GhResult(json.dumps([{"name": "X", "value": "1"}]))

    monkeypatch.setattr(module, "_run_gh", fake_run_gh)

    for _ in range(3):
        assert module._variables(["--org", "OmniNode-ai"]) == [
            {"name": "X", "value": "1"}
        ]
        module._variables(["--repo", "OmniNode-ai/omnibase_infra"])

    assert calls == [
        ["variable", "list", "--org", "OmniNode-ai", "--json", "name,value"],
        [
            "variable",
            "list",
            "--repo",
            "OmniNode-ai/omnibase_infra",
            "--json",
            "name,value",
        ],
    ]


# OMN-20864: job 114609134005 (omnibase_infra#4863, 2026-10-11T23:59:14Z) failed
# the live pass on `gh repo list failed: GraphQL: API rate limit already exceeded
# for user ID 1002253.` and the combined step reported it as routing drift.
RATE_LIMITED = "GraphQL: API rate limit already exceeded for user ID 1002253."


def _run_main(
    module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit-runner-routing.py", "--github-vars", "--policy", str(POLICY)],
    )
    code = module.main()
    return code, capsys.readouterr().out, output.read_text(encoding="utf-8")


def test_a_rate_limited_live_read_is_unreadable_not_a_finding(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A rate limit is an unread routing state, never routing drift."""
    module = _load_script()
    monkeypatch.setattr(
        module,
        "_run_gh",
        lambda args, timeout=20: _GhResult("", returncode=1, stderr=RATE_LIMITED),
    )

    code, out, github_output = _run_main(module, monkeypatch, tmp_path, capsys)

    assert code == module.EXIT_UNREADABLE
    assert code != 1
    assert "Runner routing drift" not in out
    assert "::error title=Runner audit unreadable::" in out
    assert "rate limit" in out
    assert "RUNNER_AUDIT_QUOTA" in out
    assert "findings=0" in github_output.splitlines()
    assert "unreadable=3" in github_output.splitlines()


def test_findings_of_one_live_pass_survive_a_rate_limit_in_another(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_script()
    monkeypatch.setattr(
        module,
        "audit_github_variables",
        lambda policy: [module.Finding("omnibase_core", "drifted to hosted")],
    )
    monkeypatch.setattr(
        module,
        "_run_gh",
        lambda args, timeout=20: _GhResult("", returncode=1, stderr=RATE_LIMITED),
    )

    code, out, github_output = _run_main(module, monkeypatch, tmp_path, capsys)

    assert code == 1
    assert "::error title=Runner routing drift::omnibase_core: drifted to hosted" in out
    assert "::error title=Runner audit unreadable::" in out
    assert "findings=1" in github_output.splitlines()
    assert "unreadable=2" in github_output.splitlines()


def test_a_rate_limit_names_when_the_limit_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    rate_limit = json.dumps(
        {
            "resources": {
                "core": {"limit": 5000, "remaining": 4000, "reset": 1791763200},
                "graphql": {"limit": 5000, "remaining": 0, "reset": 1791764160},
            }
        }
    )

    def fake_run_gh(args: list[str], timeout: int = 20) -> _GhResult:
        if args == ["api", "rate_limit"]:
            return _GhResult(rate_limit)
        return _GhResult("", returncode=1, stderr=RATE_LIMITED)

    monkeypatch.setattr(module, "_run_gh", fake_run_gh)

    with pytest.raises(
        module.GitHubRateLimitError, match="resets 2026-10-12T00:16:00Z"
    ):
        module._live_repository_visibility()


def test_a_failed_read_that_is_not_a_rate_limit_is_not_relabelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    monkeypatch.setattr(
        module,
        "_run_gh",
        lambda args, timeout=20: _GhResult("", returncode=1, stderr="HTTP 404"),
    )

    with pytest.raises(
        RuntimeError, match="REST repository inventory failed: HTTP 404"
    ) as raised:
        module._live_repository_visibility()
    assert not isinstance(raised.value, module.GitHubRateLimitError)


def _render_combined_step(local: str, live: str, findings: str, unreadable: str) -> str:
    import re

    import yaml

    workflow = yaml.safe_load(RUNNER_ROUTING_AUDIT_WORKFLOW.read_text())
    steps = workflow["jobs"]["audit"]["steps"]
    combined = next(s for s in steps if "combined" in s.get("name", ""))
    values = {
        "steps.local_workflows.outcome": local,
        "steps.github_vars.outcome": live,
        "steps.github_vars.outputs.findings": findings,
        "steps.github_vars.outputs.unreadable": unreadable,
    }
    rendered = re.sub(
        r"\$\{\{\s*([A-Za-z0-9_.]+)\s*\}\}",
        lambda m: values[m.group(1)],
        combined["run"],
    )
    return str(rendered)


@pytest.mark.parametrize(
    ("local", "live", "findings", "unreadable", "rc", "present", "absent"),
    [
        (
            "success",
            "failure",
            "0",
            "1",
            1,
            "Runner audit unreadable",
            "Runner routing drift",
        ),
        ("success", "failure", "1", "0", 1, "Runner routing drift", "unreadable"),
        ("failure", "success", "0", "0", 1, "Runner routing drift", "unreadable"),
        ("success", "failure", "", "", 1, "Runner audit incomplete", "drift"),
        ("success", "success", "0", "0", 0, "reported clean", "::error"),
    ],
    ids=["rate-limited", "live-finding", "local-finding", "no-verdict", "clean"],
)
def test_combined_step_names_an_unread_live_pass_as_unreadable_not_drift(
    local: str,
    live: str,
    findings: str,
    unreadable: str,
    rc: int,
    present: str,
    absent: str,
) -> None:
    """OMN-20864: the combined step said "reported findings" for a rate limit."""
    import subprocess

    script = _render_combined_step(local, live, findings, unreadable)
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == rc, result.stdout + result.stderr
    assert present in result.stdout
    assert absent not in result.stdout


@pytest.mark.live_contact(
    "tests/ci/fixtures/runner_routing_audit_rate_limit_omn20864.json"
)
def test_recorded_rate_limit_job_is_unreadable_not_drift(
    recorded_response: dict[str, Any],
) -> None:
    """OMN-20864: replay job 114609134005, whose rate limit was named drift."""
    import subprocess

    lines = recorded_response["response"]["log_lines"]
    module = _load_script()
    stderr = lines["live_pass_error"].split("gh repo list failed: ", 1)[1]
    assert module.RATE_LIMIT_RE.search(stderr)
    assert "reported findings" in lines["combined_annotation"]
    local = lines["local_outcome"].rsplit(": ", 1)[1]
    live = lines["live_outcome"].rsplit(": ", 1)[1]
    assert (local, live) == ("success", "failure")

    # The fixed live pass writes these counts for that read (asserted by
    # test_a_rate_limited_live_read_is_unreadable_not_a_finding).
    script = _render_combined_step(local, live, "0", "1")
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 1
    assert "::error title=Runner audit unreadable::" in result.stdout
    # This PR's own job 114620151828 hit the limit with no reset time reported,
    # so the annotation may not promise one.
    assert "reset time when GitHub reports one" in result.stdout
    assert "reported findings" not in result.stdout


# OMN-22478: the private-repository refusal has one exception, for the outside
# canary, and it covers that one job and nothing else.
_HOSTED_JOB = "jobs:\n  {job}:\n    runs-on: ubuntu-latest\n"
_CANARY = ".github/workflows/canary.yml"
_CANARY_EXCEPTION = {
    "repository": "floor-canary",
    "path": _CANARY,
    "job": "canary",
    "ruling": "RULING 2026-11-05T22:32:36Z lane=orchestrator-31d9",
    "reason": "test",
}


def _private_pass(
    module: Any,
    monkeypatch: pytest.MonkeyPatch,
    workflows: dict[str, dict[str, str]],
) -> None:
    """Run the real private-placement pass over fixture private repositories."""
    original = module.audit_private_repo_hosted_placement
    monkeypatch.setattr(
        module,
        "audit_private_repo_hosted_placement",
        lambda: original(
            visibility_fn=lambda org: [(name, True) for name in workflows],
            workflow_fetch_fn=lambda name: workflows[name],
        ),
    )


def _scopes(findings: list[Any]) -> list[str]:
    return sorted(f.scope for f in findings)


def test_the_canary_job_alone_is_admitted_on_a_hosted_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_script()
    _private_pass(
        module,
        monkeypatch,
        {
            "floor-canary": {
                _CANARY: "jobs:\n  canary:\n    runs-on: ubuntu-latest\n"
                "  other:\n    runs-on: ubuntu-latest\n",
                ".github/workflows/other.yml": _HOSTED_JOB.format(job="canary"),
            },
            "another-private": {
                _CANARY: _HOSTED_JOB.format(job="canary"),
                ".github/workflows/ci.yml": _HOSTED_JOB.format(job="ci"),
            },
        },
    )
    assert len(module.audit_private_repo_hosted_placement()) == 5

    left = module.audit_private_repo_hosted_exception(
        {"private_repo_hosted_exception": _CANARY_EXCEPTION}
    )

    assert _scopes(left) == sorted(
        [
            f"another-private:{_CANARY}:canary",
            "another-private:.github/workflows/ci.yml:ci",
            f"floor-canary:{_CANARY}:other",
            "floor-canary:.github/workflows/other.yml:canary",
        ]
    )


def test_without_the_policy_entry_the_canary_job_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failing control: with no entry the same job is a finding again."""
    module = _load_script()
    _private_pass(
        module,
        monkeypatch,
        {"floor-canary": {_CANARY: _HOSTED_JOB.format(job="canary")}},
    )
    assert _scopes(module.audit_private_repo_hosted_exception({})) == [
        f"floor-canary:{_CANARY}:canary"
    ]


@pytest.mark.parametrize(
    "exception",
    [
        pytest.param({**_CANARY_EXCEPTION, "repository": "floor-*"}, id="repo-glob"),
        pytest.param({**_CANARY_EXCEPTION, "repository": "other"}, id="other-repo"),
        pytest.param(
            {**_CANARY_EXCEPTION, "path": ".github/workflows/*.yml"}, id="path-glob"
        ),
        pytest.param({**_CANARY_EXCEPTION, "path": "canary.yml"}, id="bare-path"),
        pytest.param({**_CANARY_EXCEPTION, "job": "can*"}, id="job-glob"),
        pytest.param({**_CANARY_EXCEPTION, "job": ["canary"]}, id="job-list"),
        pytest.param({**_CANARY_EXCEPTION, "ruling": ""}, id="no-ruling"),
        pytest.param({**_CANARY_EXCEPTION, "reason": " "}, id="no-reason"),
        pytest.param([_CANARY_EXCEPTION], id="list-of-exceptions"),
    ],
)
def test_an_invalid_or_wider_private_exception_admits_nothing(
    monkeypatch: pytest.MonkeyPatch, exception: object
) -> None:
    module = _load_script()
    _private_pass(
        module,
        monkeypatch,
        {"floor-canary": {_CANARY: _HOSTED_JOB.format(job="canary")}},
    )

    left = module.audit_private_repo_hosted_exception(
        {"private_repo_hosted_exception": exception}
    )

    assert _scopes(left) == [f"floor-canary:{_CANARY}:canary"]


def test_the_policy_names_exactly_the_canary_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yaml

    policy = yaml.safe_load(POLICY.read_text())
    entry = policy["private_repo_hosted_exception"]
    assert (entry["repository"], entry["path"], entry["job"]) == (
        "floor-canary",
        _CANARY,
        "canary",
    )
    module = _load_script()
    _private_pass(
        module,
        monkeypatch,
        {
            "floor-canary": {
                _CANARY: "jobs:\n  canary:\n    runs-on: ubuntu-latest\n"
                "  other:\n    runs-on: ubuntu-latest\n"
            }
        },
    )
    assert _scopes(module.audit_private_repo_hosted_exception(policy)) == [
        f"floor-canary:{_CANARY}:other"
    ]


def test_main_passes_the_canary_and_still_fails_any_other_hosted_private_job(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "audit_github_variables", lambda policy: [])
    monkeypatch.setattr(module, "audit_scoped_variables", lambda policy: [])
    _private_pass(
        module,
        monkeypatch,
        {
            "floor-canary": {_CANARY: _HOSTED_JOB.format(job="canary")},
            "other-private": {_CANARY: _HOSTED_JOB.format(job="canary")},
        },
    )

    code, out, _ = _run_main(module, monkeypatch, tmp_path, capsys)

    assert code == 1
    assert f"other-private:{_CANARY}:canary" in out
    assert f"floor-canary:{_CANARY}:canary" not in out


def _hosted_infra_repository(policy: dict) -> str:
    """The one audited private infra repository, picked from the policy itself."""
    names = [
        repo
        for repo in policy["repositories"]
        if repo.endswith("_infra") and repo != "omnibase_infra"
    ]
    assert len(names) == 1, names
    return names[0]


def _hosted_infra_trusted_findings(monkeypatch: pytest.MonkeyPatch, shadow: str):
    """Audit the live policy's trusted seam for that repository only."""
    module = _load_script()
    policy = module._load_policy(POLICY)
    repo = _hosted_infra_repository(policy)
    trusted = policy["trusted_runner_variable"]
    name = trusted["name"]

    def variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [{"name": name, "value": '["ubuntu-latest"]'}]
        assert args == ["--repo", f"OmniNode-ai/{repo}"]
        return [{"name": name, "value": shadow}]

    monkeypatch.setattr(module, "_variables", variables)
    return repo, module._audit_trusted_style_variable(trusted, [repo])


_LAB_FLEET_PAIR = '["self-hosted","omnibase-ci","arch-amd64"]'


def test_infra_trusted_seam_declares_the_lab_runners_it_was_moved_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-24239: RULING 2026-12-13T17:37:00Z moved the private infra repository
    back to the lab runners; the policy must declare the value it now holds.

    Before this, the policy still declared the hosted label, so every omnibase_infra
    pull request and merge-group run failed ``CI Summary`` on the live drift finding.
    """
    _, findings = _hosted_infra_trusted_findings(monkeypatch, _LAB_FLEET_PAIR)
    assert findings == []


def test_infra_hosted_label_shadow_is_now_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: the retired hosted value is reported against the override."""
    repo, findings = _hosted_infra_trusted_findings(monkeypatch, '["ubuntu-latest"]')
    assert [f.scope for f in findings] == [repo], findings
    assert "OMNI_TRUSTED_CI_RUNS_ON_JSON drifted" in findings[0].message


def test_infra_divergent_fleet_value_is_still_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: any other value there is still reported."""
    repo, findings = _hosted_infra_trusted_findings(
        monkeypatch, '["self-hosted","omnibase-ci"]'
    )
    assert [f.scope for f in findings] == [repo], findings
    assert "OMNI_TRUSTED_CI_RUNS_ON_JSON drifted" in findings[0].message


def test_infra_public_pr_shadow_equal_to_the_lab_override_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-24239: the live public-PR shadow holds the same lab value, which the
    private-fleet-shadow rule accepts only for a private repository."""
    module = _load_script()
    policy = module._load_policy(POLICY)
    repo = _hosted_infra_repository(policy)
    trusted = policy["trusted_runner_variable"]
    public = policy["public_pr_runner_variable"]

    def variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {"name": trusted["name"], "value": '["ubuntu-latest"]'},
                {"name": public["name"], "value": '["ubuntu-latest"]'},
            ]
        if args == ["--repo", f"OmniNode-ai/{repo}"]:
            return [
                {"name": trusted["name"], "value": _LAB_FLEET_PAIR},
                {"name": public["name"], "value": _LAB_FLEET_PAIR},
            ]
        return []

    monkeypatch.setattr(module, "_variables", variables)
    monkeypatch.setattr(
        module, "_live_repository_visibility", lambda org="OmniNode-ai": [(repo, True)]
    )
    one_repo = {**policy, "repositories": [repo]}
    assert module.audit_github_variables(one_repo) == []

    monkeypatch.setattr(
        module, "_live_repository_visibility", lambda org="OmniNode-ai": [(repo, False)]
    )
    findings = module.audit_github_variables(one_repo)
    assert [f.scope for f in findings] == [repo], findings
    assert "OMNI_PUBLIC_PR_RUNS_ON_JSON drifted" in findings[0].message


def test_infra_probe_placement_map_declares_the_lab_runners() -> None:
    """OMN-24239: the probe placement map tracks the same live value."""
    module = _load_script()
    policy = module._load_policy(POLICY)
    repo = _hosted_infra_repository(policy)
    declared = policy["probe_placement_variables"][repo]
    assert declared["OMNI_TRUSTED_CI_RUNS_ON_JSON"] == _LAB_FLEET_PAIR
    assert declared["OMNI_INFRA_FLEET_RUNS_ON_JSON"] == _LAB_FLEET_PAIR
    assert policy["omninode_infra_fleet_runner_variable"]["expected_json"] == (
        _LAB_FLEET_PAIR
    )


def test_infra_override_is_derived_from_the_fleet_declaration_once() -> None:
    """OMN-24239: the repository is named once; a second override key is refused."""
    module = _load_script()
    policy = module._load_policy(POLICY)
    repo = _hosted_infra_repository(policy)
    raw = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    assert repo not in raw["trusted_runner_variable"]["repository_overrides"]
    derived = policy["trusted_runner_variable"]["repository_overrides"][repo]
    fleet = policy["omninode_infra_fleet_runner_variable"]
    assert derived["expected_json"] == fleet["expected_json"] == _LAB_FLEET_PAIR
    assert derived["revert_when"].strip()
    module._require_override_activation_gate(repo, derived)

    raw["trusted_runner_variable"]["repository_overrides"][repo] = derived
    with pytest.raises(ValueError, match="duplicates the fleet variable"):
        module._derive_fleet_overrides(raw)


# OMN-27110 AC4: a state matching the declared policy passes; a real drift of the
# private infra repository's trusted runner variable still fails.


def _routing_audit_infra_findings(
    monkeypatch: pytest.MonkeyPatch, repo_value: str | None
) -> list:
    module = _load_script()
    policy = module._load_policy(POLICY)
    repo = _hosted_infra_repository(policy)
    trusted = policy["trusted_runner_variable"]
    public = policy["public_pr_runner_variable"]

    def variables(args: list[str]) -> list[dict[str, str]]:
        if args == ["--org", "OmniNode-ai"]:
            return [
                {"name": trusted["name"], "value": '["ubuntu-latest"]'},
                {"name": public["name"], "value": '["ubuntu-latest"]'},
            ]
        if args == ["--repo", f"OmniNode-ai/{repo}"]:
            if repo_value is not None:
                return [{"name": trusted["name"], "value": repo_value}]
            return []
        return []

    monkeypatch.setattr(module, "_variables", variables)
    return module.audit_github_variables({**policy, "repositories": [repo]})


def test_routing_audit_infra_override_matching_state_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the repo shadow holds the expected lab fleet pair the audit passes."""
    findings = _routing_audit_infra_findings(monkeypatch, _LAB_FLEET_PAIR)
    assert findings == []


@pytest.mark.parametrize(
    ("repo_value", "expected_substring"),
    [
        (None, "has no repo shadow"),
        ('["ubuntu-latest"]', "drifted"),
        ('["self-hosted","omnibase-ci"]', "drifted"),
        ("not-json", "is not valid JSON"),
    ],
)
def test_routing_audit_infra_override_real_drift_fails(
    monkeypatch: pytest.MonkeyPatch,
    repo_value: str | None,
    expected_substring: str,
) -> None:
    """Drifted, missing, or malformed repo shadows each produce exactly one finding."""
    findings = _routing_audit_infra_findings(monkeypatch, repo_value)
    assert len(findings) == 1, findings
    repo = _hosted_infra_repository(_load_script()._load_policy(POLICY))
    assert findings[0].scope == repo
    assert expected_substring in findings[0].message


def test_routing_audit_infra_override_unaudited_repository_is_refused(
    tmp_path: Path,
) -> None:
    """Dropping the repository from the audited list would leave its variable unread,
    so any drift of it would pass. The policy load refuses that state."""
    module = _load_script()
    raw = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    repo = _hosted_infra_repository(module._load_policy(POLICY))
    raw["repositories"] = [name for name in raw["repositories"] if name != repo]
    edited = tmp_path / "policy.yaml"
    edited.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="are not audited, so never read"):
        module._load_policy(edited)

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.ci.detect_test_paths import (
    CI_CONTRACT_TEST_ROOT,
    COLLOCATED_TEST_ROOTS,
    PRE_COMMIT_CONFIG_PATH,
    TEST_FILE_PATTERNS,
    _is_compose_recipe,
    compute_selection,
    is_collectable_test_file_name,
    resolve_test_paths,
    split_count_for_selection,
)
from scripts.ci.test_selection_loader import load_adjacency_map
from scripts.ci.test_selection_models import EnumFullSuiteReason, ModelTestSelection

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
ADJ = REPO_ROOT / "scripts/ci/test_selection_adjacency.yaml"


# ---------------------------------------------------------------------------
# resolve_test_paths — direct path resolution
# ---------------------------------------------------------------------------


def test_single_module_change_resolves_to_one_test_dir() -> None:
    changed_files = ["src/omnibase_infra/cli/foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert paths == ["tests/unit/cli/"]


def test_test_only_change_runs_only_changed_test_dir() -> None:
    changed_files = ["tests/unit/nodes/test_foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert paths == ["tests/unit/nodes/"]


def test_integration_test_change_selects_its_own_directory() -> None:
    # OMN-15245. This test previously asserted `paths == []` on the premise
    # that "the integration job runs all integration tests on every PR anyway".
    # That premise is false: no CI job runs all of tests/integration/ on a PR.
    # `test-parallel` is the only job that runs it, and in smart-selection mode
    # it runs ONLY selected_paths -- so dropping integration paths here meant a
    # changed integration module was never collected on its own PR (recorded
    # live on OMN-15263 / omnibase_infra#2504).
    changed_files = ["tests/integration/nodes/test_foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert paths == ["tests/integration/nodes/"]


def test_ci_process_change_selects_ci_tests() -> None:
    changed_files = [
        ".github/workflows/ci.yml",
        "scripts/ci/ci_summary_gate.py",
        "config/runner_routing_policy.yaml",
    ]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    # tests/ci/ for the CI-process mapping, plus (OMN-15245) the two families
    # that exercise scripts/ — scripts/ci/ci_summary_gate.py is a scripts/ file
    # — plus (OMN-15410) the collocated roots that live inside scripts/ itself
    # and are collected via pyproject testpaths.
    #
    # OMN-18833 adds one MODULE, and it belongs here:
    # tests/integration/chains/test_event_chain_gate.py reads the changed gate
    # off disk and asserts its contents, so a diff changing that gate can break
    # it. Before the reference scan this selection could not reach it — the
    # same shape as the #3829 dev break, sitting in this repo's own test
    # expectations and read as correct. Its sibling modules in that directory
    # do not name the gate and are not selected, which is the difference
    # between +0.3% and +12.3% fleet-wide. If this list grows again, check that
    # the new entry genuinely names a changed script before widening the
    # expectation: the assertion being exact is what makes the cost observable.
    # OMN-18926 adds one MODULE, on the same terms as the OMN-18833 entry above:
    # tests/unit/db/test_application_internal_schema_provisioning_omn18926.py reads
    # scripts/ci/ci_summary_gate.py off disk and asserts that the from-empty
    # migration proof is registered STRICT in it, so a diff changing that gate can
    # break it and it genuinely belongs in this selection. Its sibling modules in
    # tests/unit/db/ do not name the gate and are not selected.
    assert paths == [
        "scripts/ci/tests/",
        "scripts/tests/",
        "tests/ci/",
        "tests/integration/chains/test_event_chain_gate.py",
        "tests/scripts/",
        "tests/unit/db/test_application_internal_schema_provisioning_omn18926.py",
        "tests/unit/scripts/",
    ]


def test_workflow_only_change_selects_ci_tests_alone() -> None:
    # No scripts/ file in this diff → no scripts test families.
    paths = resolve_test_paths(
        [".github/workflows/ci.yml", "config/runner_routing_policy.yaml"],
        adjacency_path=ADJ,
    )
    assert paths == ["tests/ci/"]


def test_precommit_config_change_resolves_to_ci_and_unit_tests() -> None:
    paths = resolve_test_paths(
        [PRE_COMMIT_CONFIG_PATH],
        adjacency_path=ADJ,
    )
    assert paths == ["tests/ci/", "tests/unit/"]


def test_ci_test_change_selects_ci_tests() -> None:
    paths = resolve_test_paths(
        ["tests/ci/test_ci_summary_gate.py"],
        adjacency_path=ADJ,
    )
    assert paths == ["tests/ci/"]


def test_unknown_source_path_produces_no_selection() -> None:
    # Files outside src/ and tests/unit/ — no unit-test mapping.
    changed_files = ["docs/README.md"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert paths == []


def test_leaf_module_change_expands_to_its_reverse_deps() -> None:
    # `diagnostics` has no reverse deps — only its own unit tests run.
    changed_files = ["src/omnibase_infra/diagnostics/foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert paths == ["tests/unit/diagnostics/"]


def test_services_module_expands_to_reverse_deps() -> None:
    # services is imported by adapters, dlq, handlers, runtime.
    # All four reverse-dep test dirs exist on disk (tests/unit/dlq/ was added by
    # the DLQ overlay work, OMN-12634), so every reverse dep is selected. Only
    # existing test directories are emitted — a missing path would abort pytest
    # collection with exit code 5.
    changed_files = ["src/omnibase_infra/services/foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    expected = sorted(
        f"tests/unit/{m}/"
        for m in ("services", "adapters", "dlq", "handlers", "runtime")
    )
    assert paths == expected
    assert "tests/unit/dlq/" in paths


def test_missing_test_directories_are_filtered_out() -> None:
    # Regression: a module present in the adjacency map (e.g. `dlq`) may have
    # source under src/ but no tests/unit/<module>/ directory. Such paths must
    # never be emitted, or pytest exits 5 ("no tests ran") and blocks the gate.
    changed_files = ["src/omnibase_infra/services/foo.py"]
    paths = resolve_test_paths(changed_files, adjacency_path=ADJ)
    assert all((REPO_ROOT / p).is_dir() for p in paths), paths


# ---------------------------------------------------------------------------
# compute_selection — escalation logic
# ---------------------------------------------------------------------------


def test_shared_module_change_escalates_to_full_suite() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/models/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.SHARED_MODULE
    assert selection.split_count == 15
    assert selection.matrix == list(range(1, 16))


def test_test_infrastructure_change_escalates_to_full_suite() -> None:
    selection = compute_selection(
        changed_files=["tests/conftest.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE


@pytest.mark.parametrize(
    "changed_file",
    [
        "src/omnibase_infra/topology/instances/local.yaml",
        "src/omnibase_infra/topology/instances/new-lane.yaml",
        "docker/catalog/database-topology/local.yaml",
        "docker/catalog/database-topology/new-lane.yaml",
    ],
)
def test_data_file_dependency_forces_full_suite(changed_file: str) -> None:
    # OMN-18266: tests open these inputs by path, outside import adjacency.
    # A data-only PR must run integration tests as well as unit tests.
    selection = compute_selection(
        changed_files=[changed_file],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        feature_flag_enabled=True,
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE
    assert selection.selected_paths == ["tests/"]
    assert selection.split_count == 15
    assert selection.matrix == list(range(1, 16))


def test_data_only_replay_of_pr_3459_forces_full_suite() -> None:
    # Exact YAML portion of merge ce70bd1eb's diff, read from git show.
    # No Python or test change may accidentally supply the missing coverage.
    changed_files = [
        "docker/catalog/database-topology/judge.yaml",
        "docker/catalog/database-topology/lakshman.yaml",
        "docker/catalog/database-topology/local.yaml",
        "docker/catalog/database-topology/onex-dev.yaml",
        "docker/catalog/database-topology/onex-prod.yaml",
        "docker/catalog/database-topology/prod.yaml",
        "docker/catalog/database-topology/stability-test.yaml",
        "docker/catalog/database-topology/test.yaml",
        "src/omnibase_infra/topology/instances/local.yaml",
        "src/omnibase_infra/topology/instances/onex-dev.yaml",
        "src/omnibase_infra/topology/instances/onex-prod.yaml",
    ]
    selection = compute_selection(
        changed_files=changed_files,
        adjacency_path=ADJ,
        ref_name="pr-branch",
        feature_flag_enabled=True,
    )
    assert selection.is_full_suite is True
    assert selection.selected_paths == ["tests/"]
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE


@pytest.mark.parametrize(
    "changed_file",
    [
        "src/omnibase_infra/topology-notes/local.yaml",
        "docker/catalog/database-topology-notes/local.yaml",
    ],
)
def test_data_file_escalation_respects_directory_boundaries(changed_file: str) -> None:
    selection = compute_selection(
        changed_files=[changed_file], adjacency_path=ADJ, ref_name="pr-branch"
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None


def test_pyproject_toml_escalates_to_full_suite() -> None:
    selection = compute_selection(
        changed_files=["pyproject.toml"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE


def test_threshold_module_count_escalates() -> None:
    # 6 distinct non-shared modules changed → THRESHOLD_MODULES.
    changed_files = [
        f"src/omnibase_infra/{m}/x.py"
        for m in ["cli", "clients", "configs", "decorators", "docker", "gateways"]
    ]
    selection = compute_selection(
        changed_files=changed_files,
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.THRESHOLD_MODULES


def test_main_branch_always_full_suite() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/x.py"],
        adjacency_path=ADJ,
        ref_name="main",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.MAIN_BRANCH


def test_small_change_returns_smart_selection_no_reason() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None
    assert "tests/unit/cli/" in selection.selected_paths
    # OMN-18542: the old ceiling of 5 was an artefact of the path-count ladder.
    # The bound is now the model's own, and the leaf selection this case probes
    # is asserted to stay on one shard by
    # tests/unit/scripts/ci/test_split_count_sizing_omn18542.py.
    assert 1 <= selection.split_count <= 15
    assert selection.matrix == list(range(1, selection.split_count + 1))


def test_precommit_config_change_selects_ci_and_unit_tests() -> None:
    selection = compute_selection(
        changed_files=[PRE_COMMIT_CONFIG_PATH],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        event_name="pull_request",
        feature_flag_enabled=True,
    )
    assert selection.is_full_suite is False
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/" in selection.selected_paths


def test_precommit_config_plus_source_keeps_both_test_mappings() -> None:
    selection = compute_selection(
        changed_files=[
            PRE_COMMIT_CONFIG_PATH,
            "src/omnibase_infra/cli/foo.py",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        event_name="pull_request",
        feature_flag_enabled=True,
    )
    assert selection.is_full_suite is False
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/" in selection.selected_paths
    assert "tests/unit/cli/" in selection.selected_paths


def test_no_matching_non_doc_files_falls_back_to_unit_root() -> None:
    # An unclassified, non-doc change (no src/, tests/, scripts/, CI-process,
    # or docs mapping) has no test mapping → conservative fallback.
    # NOTE (OMN-15245): this used to be probed with a scripts/*.sh path, which
    # is no longer unclassified — scripts/ now maps to the tests that actually
    # exercise it. Probed here with a config file instead (OMN-26884: every docker/ path now
    # maps to its reader roots, so docker/ is no longer unclassified).
    selection = compute_selection(
        changed_files=["config/some_new_service.yaml"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == ["tests/unit/"]
    # OMN-18542: this assertion used to read `== 1`, and that 1 was the defect.
    # The fallback is the whole unit tree -- 28,455 cases measured 2026-09-16 --
    # and one shard ran it at 11.9-15.0 minutes against a 15-minute ceiling. The
    # shard count is now sized to the population, so this pins the sizing rule
    # rather than a number that ages. Detail:
    # tests/unit/scripts/ci/test_split_count_sizing_omn18542.py.
    assert selection.split_count == split_count_for_selection(["tests/unit/"])
    assert selection.split_count > 1
    assert selection.matrix == list(range(1, selection.split_count + 1))


# ---------------------------------------------------------------------------
# Docs-only exemption (OMN-14753 regression coverage)
# ---------------------------------------------------------------------------


def test_docs_only_markdown_change_selects_nothing() -> None:
    # Reproduces the reported bug: a single new .md file under docs/runbooks/
    # must NOT map to selected_paths=['tests/unit/'] (the full unit tree).
    selection = compute_selection(
        changed_files=["docs/runbooks/some-new-runbook.md"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None
    assert selection.selected_paths == []
    assert selection.split_count == 1
    assert selection.matrix == [1]


def test_docs_only_top_level_markdown_selects_nothing() -> None:
    # A top-level markdown file (e.g. CLAUDE.md) not under docs/ is still
    # provably documentation by its .md suffix.
    selection = compute_selection(
        changed_files=["CLAUDE.md"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == []


def test_multiple_docs_only_files_select_nothing() -> None:
    selection = compute_selection(
        changed_files=[
            "docs/runbooks/foo.md",
            "docs/architecture/bar.md",
            "README.md",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == []


def test_docs_plus_shared_module_change_still_escalates() -> None:
    # A mixed diff (docs + a shared-module source file) must NOT take the
    # docs-only exemption -- shared-module escalation still applies.
    selection = compute_selection(
        changed_files=["docs/runbooks/foo.md", "src/omnibase_infra/models/x.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.SHARED_MODULE


def test_docs_plus_unclassified_code_change_falls_back_not_exempt() -> None:
    # Mixed diff: docs + an unrelated, unclassified non-doc path. Not ALL
    # files are docs, so the exemption must not fire; the conservative
    # tests/unit/ fallback still applies (ambiguous changes still escalate).
    selection = compute_selection(
        changed_files=[
            "docs/runbooks/foo.md",
            "config/some_new_service.yaml",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == ["tests/unit/"]


def test_docs_under_test_infrastructure_path_still_escalates() -> None:
    # A markdown file under a test-infrastructure directory (tests/fixtures/)
    # is ambiguous/shared by path, not provably inert -- test-infrastructure
    # escalation (checked before the docs-only exemption) still wins.
    selection = compute_selection(
        changed_files=["tests/fixtures/README.md"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE


def test_feature_flag_off_returns_full_suite() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        feature_flag_enabled=False,
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.FEATURE_FLAG_OFF
    assert selection.split_count == 15
    assert selection.matrix == list(range(1, 16))


def test_schedule_event_escalates_to_full_suite() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        event_name="schedule",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.SCHEDULED
    assert selection.split_count == 15
    assert selection.matrix == list(range(1, 16))


def test_merge_group_event_escalates_to_full_suite() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
        event_name="merge_group",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.MERGE_GROUP
    assert selection.split_count == 15
    assert selection.matrix == list(range(1, 16))


def test_full_suite_split_count_is_15() -> None:
    """Infra uses 15 splits (not 40 like core)."""
    selection = compute_selection(
        changed_files=["src/omnibase_infra/models/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.split_count == 15
    assert len(selection.matrix) == 15


# ---------------------------------------------------------------------------
# OMN-15245: changed-test coverage invariant (fail-closed)
#
# Invariant: any CHANGED path under tests/ is covered by the emitted selection.
# Narrowing may add tests, never drop a test file the diff itself touched.
#
# Two recorded live instances are replayed verbatim below. Both produced a green
# CI run that never collected the changed test modules:
#   * OMN-15218 / omnibase_infra#2493 -- scripts/ + tests/scripts/ diff selected
#     ["tests/unit/"] (22053 tests, none of them the 47 new ones).
#   * OMN-15263 / omnibase_infra#2504 -- six-test-file diff selected
#     ["tests/ci/"] (run 30296123866, Detect Changes job 90082641865); the five
#     changed tests/integration/** modules were never collected on the very PR
#     that existed to repair them.
# ---------------------------------------------------------------------------

# Recorded diff, OMN-15218 / omnibase_infra#2493.
OMN_15218_DIFF = [
    "scripts/preflight_lane_deploy_attribution.py",
    "src/omnibase_infra/handlers/handler_runtime_deploy.sh",
    "scripts/runtime_build/refresh_stability_lane.sh",
    "tests/scripts/test_preflight_lane_deploy_attribution.py",
    "tests/scripts/test_deploy_runtime_lane_attribution.py",
]

# Recorded diff, OMN-15263 / omnibase_infra#2504.
OMN_15263_DIFF = [
    "tests/ci/test_compose_required_env_coverage.py",
    "tests/integration/docker/test_docker_integration.py",
    "tests/integration/infra/test_dev_runtime_compose_render.py",
    "tests/integration/infra/test_judge_compose_render.py",
    "tests/integration/infra/test_prod_runtime_compose_render.py",
    "tests/integration/infra/test_stability_test_runtime_compose_render.py",
]


def _is_collected_by(selected_paths: list[str], changed_path: str) -> bool:
    """True when pytest, given `selected_paths`, would collect `changed_path`."""
    return any(changed_path.startswith(sel) for sel in selected_paths)


def test_omn15218_scripts_diff_selects_the_changed_test_modules() -> None:
    selection = compute_selection(
        changed_files=OMN_15218_DIFF,
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    uncollected = [
        p
        for p in OMN_15218_DIFF
        if p.startswith("tests/") and not _is_collected_by(selection.selected_paths, p)
    ]
    assert not uncollected, (
        f"changed test files dropped by narrowing: {uncollected} "
        f"(selection={selection.selected_paths})"
    )
    # The recorded fail-open output, asserted as a non-result.
    assert selection.selected_paths != ["tests/unit/"]


def test_omn15263_test_file_diff_selects_the_changed_integration_modules() -> None:
    selection = compute_selection(
        changed_files=OMN_15263_DIFF,
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    # tests/integration/docker/ is excluded by design (see the docker carve-out
    # test below); every other changed test path must be collected.
    expected_collected = [
        p for p in OMN_15263_DIFF if not p.startswith("tests/integration/docker/")
    ]
    uncollected = [
        p
        for p in expected_collected
        if not _is_collected_by(selection.selected_paths, p)
    ]
    assert not uncollected, (
        f"changed test files dropped by narrowing: {uncollected} "
        f"(selection={selection.selected_paths})"
    )
    assert "tests/ci/" in selection.selected_paths
    assert "tests/integration/infra/" in selection.selected_paths
    # The recorded fail-open output, asserted as a non-result.
    assert selection.selected_paths != ["tests/ci/"]


@pytest.mark.parametrize(
    "changed_test_path",
    [
        "tests/scripts/test_some_script.py",
        "tests/integration/runtime/test_some_seam.py",
        "tests/nodes/test_some_node.py",
        "tests/services/test_some_service.py",
        "tests/replay/test_some_replay.py",
        "tests/audit/test_some_audit.py",
        "tests/redeploy/test_some_redeploy.py",
        "tests/ci/test_some_ci_gate.py",
        "tests/unit/cli/test_some_cli.py",
    ],
)
def test_changed_test_file_is_never_dropped_by_narrowing(
    changed_test_path: str,
) -> None:
    selection = compute_selection(
        changed_files=[changed_test_path],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert _is_collected_by(selection.selected_paths, changed_test_path), (
        f"{changed_test_path} not collected by {selection.selected_paths}"
    )


def test_changed_test_file_survives_alongside_a_source_change() -> None:
    # Mixed diff: the source mapping and the changed-test coverage must BOTH
    # be present -- the test file is additive, not a replacement.
    changed = [
        "src/omnibase_infra/cli/foo.py",
        "tests/integration/runtime/test_some_seam.py",
    ]
    selection = compute_selection(
        changed_files=changed,
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/unit/cli/" in selection.selected_paths
    assert _is_collected_by(
        selection.selected_paths, "tests/integration/runtime/test_some_seam.py"
    )


def test_changed_docker_integration_test_is_not_selected() -> None:
    # Documented carve-out, NOT a fail-open: tests/integration/docker/ is
    # --ignore'd by BOTH pytest steps in ci.yml (smart and full suite), so
    # selecting it can never make it run -- it would only make pytest exit 5
    # ("no tests ran") when it is the sole selected path. That family has its
    # own gate: docker-build.yml runs tests/integration/docker/ on a paths
    # filter that includes tests/integration/docker/**.
    selection = compute_selection(
        changed_files=["tests/integration/docker/test_docker_integration.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/integration/docker/" not in selection.selected_paths
    # Falls back to the conservative unit root rather than emitting nothing.
    assert selection.selected_paths == ["tests/unit/"]


def test_root_level_module_pytest_cannot_collect_escalates_to_full_suite() -> None:
    # OMN-15245 escalation, narrowed by OMN-16745. A root-level module that
    # pytest would NOT collect (it matches neither `python_files` pattern) is
    # genuinely unnarrowable: handing it to pytest collects nothing (exit 5),
    # and as a shared helper importable by any suite its blast radius is the
    # whole tree. That is still a full-suite escalation.
    selection = compute_selection(
        changed_files=["tests/infrastructure_config.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.CHANGED_TEST_UNNARROWABLE
    assert selection.split_count == 15


def test_markdown_under_tests_does_not_force_a_test_selection() -> None:
    # The coverage invariant is about executable test modules. A .md file under
    # tests/ is still provably inert (OMN-14753 docs-only exemption).
    selection = compute_selection(
        changed_files=["knowledge-base:guides/omnibase-infra-replay-tests.md"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == []


# ---------------------------------------------------------------------------
# OMN-15245: scripts/ family mapping
# ---------------------------------------------------------------------------


def test_scripts_change_selects_the_tests_that_exercise_scripts() -> None:
    # scripts/ in this repo holds deploy-path and governance-guard code. Its
    # tests live in tests/scripts/ and tests/unit/scripts/; before OMN-15245 a
    # scripts/ change mapped to neither (it fell through to the blanket
    # tests/unit/ fallback, which exercises none of them).
    selection = compute_selection(
        changed_files=["src/omnibase_infra/handlers/handler_runtime_deploy.sh"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert "tests/scripts/" in selection.selected_paths
    assert "tests/unit/scripts/" in selection.selected_paths


def test_migration_tree_change_selects_the_fence_parity_ratchet() -> None:
    # OMN-15336 item 4 repair follow-up: docker/migrations/forward/ lives
    # outside src/, scripts/, and tests/, so a change there (the grandfather
    # manifest, a new node .sql, or its _ledger row) previously produced NO
    # selection at all and fell through to the tests/unit/ fallback -- which
    # does not contain tests/scripts/test_node_migration_fence_parity.py, the
    # ratchet guarding the FORCE-RLS grandfather snapshot against a laundered
    # addition. Reproduces the realistic breach set: the grandfather
    # manifest, a new FORCE-RLS .sql, and its ledger row.
    selection = compute_selection(
        changed_files=[
            "docker/migrations/forward/grandfathered-force-rls-migrations.yaml",
            "docker/migrations/forward/nodes/node_projection_savings/"
            "0099_new_force_rls_breach.sql",
            "docker/migrations/forward/_ledger/application-migrations.tsv",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert "tests/scripts/" in selection.selected_paths
    # ADDITIVE fix-forward: tests/unit/ must ALSO be selected. The first cut
    # of this mapping gave migration-tree changes their own non-empty
    # selection, which silently suppressed `compute_selection`'s
    # `if not selected: selected = ["tests/unit/"]` fallback -- turning an
    # addition into a swap and dropping real tests/unit/ coverage
    # (tests/unit/migrations/, test_schema_fingerprint.py, etc.) for exactly
    # this class of change. See MIGRATION_TREE_PREFIX's comment.
    assert "tests/unit/" in selection.selected_paths
    # Still deliberately NOT tests/unit/scripts/ -- the ratchet lives only in
    # tests/scripts/, and this keeps the ratchet-specific footprint to that
    # directory (tests/unit/ above is the separately-justified blanket
    # fallback restoration, not a scripts/-style targeted mapping).
    assert "tests/unit/scripts/" not in selection.selected_paths


def test_ordinary_migration_change_selects_both_ratchet_and_unit_fallback() -> None:
    # OMN-15336 fix-forward: the common case is NOT a FORCE-RLS breach -- it's
    # an ordinary new node migration .sql plus its _ledger row, no
    # grandfather YAML involved. Before this fix, giving MIGRATION_TREE_PREFIX
    # its own selection swapped this diff's coverage from the whole
    # tests/unit/ tree down to tests/scripts/ alone (the exact
    # under-selection false-green class the selector doctrine warns about).
    # It must select both: the fence-parity ratchet AND the pre-existing
    # tests/unit/ coverage this class of change always had via the
    # conservative fallback.
    selection = compute_selection(
        changed_files=[
            "docker/migrations/forward/nodes/node_projection_registration/"
            "0004_node_service_registry_no_force_rls.sql",
            "docker/migrations/forward/_ledger/application-migrations.tsv",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert "tests/scripts/" in selection.selected_paths
    assert "tests/unit/" in selection.selected_paths


def test_compose_recipe_change_beside_a_ci_test_keeps_the_unit_fallback() -> None:
    # omnibase_infra#5437 changed docker/docker-compose.infra.yml and
    # tests/ci/test_bifrost_lane_overlay.py. The tests/ci/ mapping made the
    # selection non-empty, which suppressed the tests/unit/ fallback the compose
    # file had when changed alone, so tests/unit/docker/
    # test_lane_overlay_dir_resolution.py -- which failed on that tree in the
    # merge-group full suite -- never ran on the pull request.
    changed = [
        "docker/docker-compose.infra.yml",
        "tests/ci/test_bifrost_lane_overlay.py",
    ]
    selection = compute_selection(
        changed_files=changed, adjacency_path=ADJ, ref_name="pr-branch"
    )
    assert selection.is_full_suite is False
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/" in selection.selected_paths


def test_compose_recipe_alone_still_selects_the_unit_tree() -> None:
    selection = compute_selection(
        changed_files=["docker/docker-compose.dev-lane.yml"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    # OMN-26884: the recipe keeps tests/unit/ and also gains the docker/ readers.
    assert selection.selected_paths == [
        "tests/ci/",
        "tests/unit/",
        "tests/unit/docker/",
        "tests/unit/infra/",
    ]


@pytest.mark.parametrize(
    "compose_path",
    [
        "docker/domain-adapter-proof/compose.yml",
        "docker/docker-compose.infra.override.yaml",
    ],
)
def test_each_nested_or_override_compose_path_alone_keeps_the_unit_fallback(
    compose_path: str,
) -> None:
    # One compose path per case beside the tests/ci/ module: a regression in
    # nested-directory or .yaml-suffix matching fails its own case instead of
    # hiding behind the other path.
    selection = compute_selection(
        changed_files=[compose_path, "tests/ci/test_bifrost_lane_overlay.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/" in selection.selected_paths


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("docker/docker-compose.infra.yml", True),
        ("docker/docker-compose.infra.override.yaml", True),
        ("docker/compose.yml", True),
        ("docker/domain-adapter-proof/compose.yaml", True),
        ("docker/foo.yml", False),
        ("docker/compose-notes.yml", False),
        ("compose.yml", False),
        ("docker-compose.yml", False),
        ("docker/docker-compose.infra.md", False),
    ],
)
def test_is_compose_recipe_matches_only_compose_yaml_under_docker(
    path: str, expected: bool
) -> None:
    assert _is_compose_recipe(path) is expected


DOCKER_TREE_READER_ROOTS = ["tests/ci/", "tests/unit/docker/", "tests/unit/infra/"]


@pytest.mark.parametrize(
    "docker_path",
    [
        "docker/Dockerfile.runtime",
        "docker/entrypoint-runtime.sh",
        "docker/foo.yml",
        "docker/migrations/forward/001_example.sql",
    ],
)
def test_any_docker_tree_path_alone_selects_its_reader_roots(
    docker_path: str,
) -> None:
    # OMN-26884: a lone docker/Dockerfile.runtime change selected nothing that
    # reads it at the PR head and was ejected by the merge-group full suite.
    # Every path under docker/ selects the three roots whose tests read it.
    selection = compute_selection(
        changed_files=[docker_path], adjacency_path=ADJ, ref_name="pr-branch"
    )
    assert selection.is_full_suite is False
    for root in DOCKER_TREE_READER_ROOTS:
        assert root in selection.selected_paths


def test_docker_tree_path_is_additive_beside_another_mapping() -> None:
    selection = compute_selection(
        changed_files=["docker/Dockerfile.runtime", "scripts/ci/detect_test_paths.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    for root in DOCKER_TREE_READER_ROOTS:
        assert root in selection.selected_paths
    assert "scripts/ci/tests/" in selection.selected_paths


def test_path_outside_docker_tree_does_not_select_docker_unit_roots() -> None:
    selection = compute_selection(
        changed_files=["dockerfile-notes.md", "tests/ci/test_bifrost_lane_overlay.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/unit/docker/" not in selection.selected_paths
    assert "tests/unit/infra/" not in selection.selected_paths


@pytest.mark.parametrize("other_path", ["docker/foo.yml", "compose.yml"])
def test_non_compose_yaml_beside_a_ci_test_does_not_add_the_unit_tree(
    other_path: str,
) -> None:
    # Over-selection guard: a YAML under docker/ that is not a compose recipe,
    # and a compose-named file outside docker/, must not pull tests/unit/ in.
    selection = compute_selection(
        changed_files=[other_path, "tests/ci/test_bifrost_lane_overlay.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/" not in selection.selected_paths


def test_scripts_ci_change_still_selects_ci_process_tests() -> None:
    # No regression on the existing CI-process mapping: scripts/ci/ keeps
    # selecting tests/ci/, and now also picks up the scripts test families.
    selection = compute_selection(
        changed_files=["scripts/ci/detect_test_paths.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/ci/" in selection.selected_paths
    assert "tests/unit/scripts/" in selection.selected_paths


# ---------------------------------------------------------------------------
# OMN-15410: collocated test roots must be selectable by a NARROWED run
#
# The four roots collected by OMN-15410 live next to their code, not under
# tests/. Adding them to pyproject `testpaths` only makes the FULL suite run
# them; a narrowed smart-selection run reaches nothing it is not explicitly
# mapped to. Without these mappings the roots would be "collected" only in the
# sense that an unrelated escalation might happen to run them — a weaker
# guarantee than the OMN-15378 class demands.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changed_file", "expected_root"),
    [
        ("scripts/ci/ci_summary_gate.py", "scripts/ci/tests/"),
        ("scripts/seed-keycloak-clients.py", "scripts/tests/"),
        (
            "scripts/runtime_build/refresh_stability_lane.sh",
            "scripts/runtime_build/tests/",
        ),
        (
            "src/omnibase_infra/services/observability/agent_actions/consumer.py",
            "src/omnibase_infra/services/observability/agent_actions/tests/",
        ),
    ],
)
def test_collocated_root_is_selected_by_a_change_to_its_own_code(
    changed_file: str, expected_root: str
) -> None:
    selection = compute_selection(
        changed_files=[changed_file],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False, (
        "this case must prove NARROWED selection reaches the root, not that an "
        "escalation ran everything"
    )
    assert expected_root in selection.selected_paths, (
        f"{changed_file} did not select its collocated test root "
        f"{expected_root} (selection={selection.selected_paths})"
    )


def test_selected_path_contract_admits_collocated_roots_but_not_source_dirs() -> None:
    """OMN-15410 widened ``TestPath`` — prove it widened, and no further.

    The original pattern accepted only ``tests/...``, so ``ModelTestSelection``
    raised ``string_pattern_mismatch`` the moment the selector tried to emit a
    collocated root. The replacement still requires the final path component to
    be ``tests``, so the selector cannot hand pytest a source directory.
    """
    for root in COLLOCATED_TEST_ROOTS.values():
        ModelTestSelection(
            selected_paths=[root],
            split_count=1,
            is_full_suite=False,
            matrix=[1],
        )

    for rejected in (
        "src/omnibase_infra/services/",  # a source dir, not a tests dir
        "scripts/ci/tests",  # missing trailing slash
        "scripts/ci/testsuite/",  # `tests` must be the whole component
    ):
        with pytest.raises(ValidationError):
            ModelTestSelection(
                selected_paths=[rejected],
                split_count=1,
                is_full_suite=False,
                matrix=[1],
            )


def test_collocated_test_roots_all_exist_on_disk() -> None:
    # A mapping to a directory that does not exist would hand pytest a bad
    # path; _resolve filters those out silently, so the mapping would be a
    # no-op rather than an error. Assert the real thing instead.
    for source_prefix, root in COLLOCATED_TEST_ROOTS.items():
        assert (REPO_ROOT / root).is_dir(), (
            f"COLLOCATED_TEST_ROOTS maps {source_prefix!r} -> {root!r}, which is "
            "not a directory; the selector would silently drop it."
        )


# ---------------------------------------------------------------------------
# OMN-15245: no-regression -- narrowing still works for pure src diffs
# ---------------------------------------------------------------------------


def test_pure_src_diff_still_narrows_to_module_tests() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None
    assert selection.selected_paths == ["tests/unit/cli/"]
    assert selection.split_count == 1


def test_pure_src_diff_with_reverse_deps_still_narrows() -> None:
    selection = compute_selection(
        changed_files=["src/omnibase_infra/services/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == sorted(
        f"tests/unit/{m}/"
        for m in ("services", "adapters", "dlq", "handlers", "runtime")
    )
    # The whole tests/ tree is NOT selected -- narrowing is still real.
    assert "tests/" not in selection.selected_paths
    assert not any(p.startswith("tests/integration/") for p in selection.selected_paths)


# ---------------------------------------------------------------------------
# OMN-16745: the CI-contract class for .github/workflows diffs
#
# Ruling (see the block comment above CI_CONTRACT_TEST_ROOT in
# scripts/ci/detect_test_paths.py): the necessary and sufficient proof for a
# `.github/workflows`-only diff is the CI-contract class -- the workflow-shape
# and required-context tests under tests/ci/ -- plus, when the diff also
# touches a test module, that module itself. The Python unit suite is neither:
# no test under tests/unit/ has an outcome a workflow YAML edit can change.
#
# These tests assert the selected CLASS by name, not a smaller test count.
# ---------------------------------------------------------------------------


def test_omn16745_workflow_only_diff_selects_the_ci_contract_class() -> None:
    """AC2: a `.github/workflows`-only diff deterministically selects the class."""
    selection = compute_selection(
        changed_files=[
            ".github/workflows/no-raw-prod-bypass.yml",
            ".github/workflows/ci.yml",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None
    assert selection.selected_paths == [CI_CONTRACT_TEST_ROOT]


def test_omn16745_ci_contract_class_is_a_populated_runnable_suite() -> None:
    """AC4: the substitute proof is a real suite, not a name with nothing in it.

    Operating Rule #5 -- a class that is defined but never runs anything is a
    regression, not a fix. Asserted positively: the root exists, and at least
    one module in it reads the workflow tree the class stands in for.
    """
    root = REPO_ROOT / CI_CONTRACT_TEST_ROOT
    assert root.is_dir(), f"{CI_CONTRACT_TEST_ROOT} is not a directory"
    workflow_aware = [
        path
        for path in sorted(root.rglob("test_*.py"))
        if ".github/workflows" in path.read_text(encoding="utf-8")
    ]
    assert workflow_aware, (
        f"{CI_CONTRACT_TEST_ROOT} contains no module that asserts anything about "
        ".github/workflows; the CI-contract class would be a no-op substitute"
    )


def test_omn16745_workflow_plus_its_own_test_narrows_to_that_test() -> None:
    """The stranded shape: a workflow edit plus the test module that proves it.

    Before OMN-16745 the root-level test module escalated the WHOLE diff to the
    15-split full suite (`changed_test_unnarrowable`) -- a suite that contains
    neither the workflow nor, on the smart step, that module's own directory.
    A root-level module IS narrowable: to itself, at file grain.
    """
    root_test = "tests/test_compose_profile_teardown_policy.py"
    selection = compute_selection(
        changed_files=[".github/workflows/ci.yml", root_test],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.full_suite_reason is None
    assert selection.selected_paths == sorted([CI_CONTRACT_TEST_ROOT, root_test])


def test_omn16745_root_level_test_module_alone_selects_itself() -> None:
    root_test = "tests/test_compose_profile_teardown_policy.py"
    selection = compute_selection(
        changed_files=[root_test],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == [root_test]
    assert _is_collected_by(selection.selected_paths, root_test)


def test_omn16745_vanished_root_level_test_is_not_handed_to_pytest() -> None:
    """A deleted/renamed root-level test module must not reach pytest.

    Same rule `_resolve` already applies to directories: a path that is not on
    disk would abort collection with exit 5. It contributes nothing, and the
    rest of the diff keeps its own rules -- here, the CI-contract class.
    """
    selection = compute_selection(
        changed_files=[
            ".github/workflows/ci.yml",
            "tests/test_deleted_by_this_diff.py",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert selection.selected_paths == [CI_CONTRACT_TEST_ROOT]


def test_omn16745_test_file_patterns_mirror_pyproject_python_files() -> None:
    """The collectability test must equal pytest's own collection rule.

    If `python_files` widens and this constant does not, the selector would
    classify a newly-collectable module as unnarrowable (over-escalating) or,
    worse, emit a module pytest will not collect.
    """
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    declared = pyproject["tool"]["pytest"]["ini_options"]["python_files"]
    assert sorted(TEST_FILE_PATTERNS) == sorted(declared)


@pytest.mark.parametrize(
    ("name", "collectable"),
    [
        ("test_compose_profile_teardown_policy.py", True),
        ("something_test.py", True),
        ("infrastructure_config.py", False),
        ("conftest.py", False),
        ("__init__.py", False),
    ],
)
def test_omn16745_collectability_classifier(name: str, collectable: bool) -> None:
    assert is_collectable_test_file_name(name) is collectable


# --- AC3: fail-closed preserved on mixed diffs -----------------------------


def test_omn16745_workflow_plus_shared_module_still_escalates() -> None:
    selection = compute_selection(
        changed_files=[".github/workflows/ci.yml", "src/omnibase_infra/models/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.SHARED_MODULE


def test_omn16745_workflow_plus_test_infrastructure_still_escalates() -> None:
    selection = compute_selection(
        changed_files=[".github/workflows/ci.yml", "tests/conftest.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.TEST_INFRASTRUCTURE


def test_omn16745_workflow_plus_root_helper_module_still_escalates() -> None:
    # The root-level non-collectable module carries the escalation even when
    # the rest of the diff is provably CI-contract-class.
    selection = compute_selection(
        changed_files=[".github/workflows/ci.yml", "tests/infrastructure_config.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.CHANGED_TEST_UNNARROWABLE


def test_omn16745_workflow_plus_narrowable_source_keeps_both_classes() -> None:
    # "Escalates under the Python path's rules" -- and this Python path's rule
    # is a narrowing, so the CI-contract class rides alongside it, additively.
    selection = compute_selection(
        changed_files=[".github/workflows/ci.yml", "src/omnibase_infra/cli/foo.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert CI_CONTRACT_TEST_ROOT in selection.selected_paths
    assert "tests/unit/cli/" in selection.selected_paths


def test_omn16745_root_level_test_file_is_a_valid_selection_target() -> None:
    """The output contract widened exactly as far as the rulings need.

    A module pytest collects is emittable at any depth under `tests/`
    (OMN-18833 extended this from the root, for the scripts/-reference scan);
    a helper it does not collect, and any source file, still are not.
    """
    for accepted in (
        "tests/test_compose_profile_teardown_policy.py",
        # OMN-18833: a nested module is emittable now. A test that NAMES a
        # changed script is the unit the script can break, and paying its whole
        # directory for it costs +12.3% collectable modules against +0.3%.
        "tests/unit/cli/test_foo.py",
        "tests/unit/observability/runner_health/test_deploy_runner_health_cron.py",
    ):
        ModelTestSelection(
            selected_paths=[accepted],
            split_count=1,
            is_full_suite=False,
            matrix=[1],
        )
    for rejected in (
        "tests/infrastructure_config.py",  # pytest would not collect it
        "tests/unit/cli/helpers.py",  # nor this one, at any depth
        "src/omnibase_infra/cli/foo.py",  # never a source file
    ):
        with pytest.raises(ValidationError):
            ModelTestSelection(
                selected_paths=[rejected],
                split_count=1,
                is_full_suite=False,
                matrix=[1],
            )


def test_shared_module_escalation_unchanged_by_coverage_invariant() -> None:
    # A shared-module diff that ALSO changes a test file still escalates to the
    # full suite -- escalation outranks the additive coverage rule.
    selection = compute_selection(
        changed_files=[
            "src/omnibase_infra/models/foo.py",
            "tests/integration/runtime/test_some_seam.py",
        ],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is True
    assert selection.full_suite_reason == EnumFullSuiteReason.SHARED_MODULE


# =============================================================================
# OMN-18012 -- BOUNDARY source -> its integration proof
# =============================================================================
# The second half of escape 6, and it is independent of the pre-push hook: the
# adjacency map can only ever emit `tests/unit/<module>/`, so a change to a
# boundary module selected its MOCKS and nothing else. Measured against dev
# before this change: `src/omnibase_infra/event_bus/kafka_auth.py` emitted
# seven tests/unit/* directories and ZERO integration paths, while the only
# suite in the repo that exercises that module against a real auth-required
# broker is tests/integration/customer_path/.


def test_a_boundary_source_change_selects_its_integration_suite() -> None:
    """The named test of the ticket: a boundary change selects its integration tests."""
    selection = compute_selection(
        changed_files=["src/omnibase_infra/event_bus/kafka_auth.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert selection.is_full_suite is False
    assert "tests/integration/customer_path/" in selection.selected_paths


def test_the_boundary_edge_is_additive_not_a_replacement() -> None:
    """The unit mapping is the MOCKED half, and it is exactly what stayed green
    while the boundary was broken. The boundary file keeps every unit target it
    already had and GAINS the integration suite."""
    selection = compute_selection(
        changed_files=["src/omnibase_infra/event_bus/kafka_auth.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/unit/event_bus/" in selection.selected_paths
    assert "tests/integration/customer_path/" in selection.selected_paths


def test_a_non_boundary_file_in_the_same_module_gains_nothing() -> None:
    """NEGATIVE CONTROL. The mapping is per-file and hand-curated; it must not
    behave like a wildcard over the module, or every event_bus edit would take
    a lab slot."""
    selection = compute_selection(
        changed_files=["src/omnibase_infra/event_bus/kafka_transport.py"],
        adjacency_path=ADJ,
        ref_name="pr-branch",
    )
    assert "tests/unit/event_bus/" in selection.selected_paths
    assert not [
        p for p in selection.selected_paths if p.startswith("tests/integration/")
    ]


def test_every_boundary_target_exists_on_disk() -> None:
    """A mapping to a directory that does not exist hands pytest a path that
    aborts collection with exit 5. `_resolve` filters missing targets, so a
    stale entry would be silently INERT -- which is the failure mode this
    whole ticket exists to remove. Assert the entries are live."""
    config = load_adjacency_map(ADJ)
    assert config.boundary_integration_tests, "the mapping must not be empty"
    for source, targets in config.boundary_integration_tests.items():
        assert (REPO_ROOT / source.rstrip("/")).exists(), source
        for target in targets:
            assert (REPO_ROOT / target).is_dir(), target


def test_a_boundary_target_outside_tests_integration_is_rejected(
    tmp_path: Path,
) -> None:
    """Fail-closed on the config itself: this edge costs a lab slot, so it may
    only ever point at an integration directory."""
    raw = ADJ.read_text(encoding="utf-8").replace(
        "  src/omnibase_infra/event_bus/kafka_auth.py:\n    - tests/integration/customer_path/\n",
        "  src/omnibase_infra/event_bus/kafka_auth.py:\n    - tests/unit/event_bus/\n",
        1,
    )
    bad = tmp_path / "adjacency.yaml"
    bad.write_text(raw, encoding="utf-8")
    with pytest.raises(
        ValueError, match="must be a directory under tests/integration/"
    ):
        load_adjacency_map(bad)

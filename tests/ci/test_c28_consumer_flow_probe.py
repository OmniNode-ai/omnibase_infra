# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Offline grading tests for the C28 consumer-flow producer (OMN-19812).

The green observation below is built in this file, shaped exactly like what
``observe_lane`` returned on the lab dev lane on 2026-09-26 (409 live groups,
two pages, the two named kinds, the applied topic advancing). Every red case is
that observation with ONE property broken, so each test says which property of
the lane the verdict turns on.

Three inputs are REAL BYTES, captured from that lane rather than typed:

* ``runtime_seam_probe_prefixed.captured.txt`` -- the seam's own log lines for a
  malformed payload this probe published (correlation prefixed ``c28c28c2-c28c-``).
* ``runtime_seam_unprefixed.captured.txt`` -- the same seam refusing a payload
  published by hand with an ordinary correlation id, which is exactly what a
  natural error looks like to the probe and must count as one.
* ``rpk_describe_partitions.captured.txt`` -- ``rpk topic describe -p`` output.

Both logs are the lines naming the seam (``ModelConsumerFlowStallAlert``,
``boundary_swallow_prevented``, ``Auto-wiring callback error``) filtered, in
order and unmodified, out of ``docker logs omninode-runtime`` windows at
2026-09-26T19:34Z and 19:44Z.

Clause 2's mutation is exercised against the REAL ``handler_wiring.py`` in this
checkout. Nothing here touches docker, the network or a lane.
"""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_lane import (
    ModelConsumerFlowLane,
)
from scripts.ci import c28_consumer_flow_probe as probe

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "omn19812"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "chain-canary-c28-consumer-flow.yml"

AUDIT = "local.omnibase_infra.node_ledger_projection_compute.consume.1.6.1"
REDUCER = "local.omnimarket.projection_consumer_flow.consume.1.0.1"

#: Each kind's topic as the grader under test names it, so a row built here
#: follows the grader's table and the node contract instead of repeating a literal.
KIND_TOPIC = {kind: topic for kind, _prefix, topic, _counter in probe.KINDS}
AUDIT_TOPIC = KIND_TOPIC["audit_projection_consumer"]
REDUCER_TOPIC = KIND_TOPIC["publishing_reducer"]
RECORDED_LANE = ModelConsumerFlowLane.from_compose_project("omnibase-infra")


def _row(
    group: str, topic: str, start: str, *, n_in: Any, n_out: Any, state: str
) -> dict[str, Any]:
    return {
        "consumer_group": group,
        "topic": topic,
        "window_start": start,
        "messages_in": n_in,
        "messages_out": n_out,
        "flow_state": state,
    }


def _sample(i: int) -> list[dict[str, Any]]:
    start = f"2026-09-26T19:4{i}:26.257435+00:00"
    return [
        _row(
            AUDIT,
            AUDIT_TOPIC,
            start,
            n_in=4,
            n_out=0,
            state="CONSUMING",
        ),
        _row(
            REDUCER,
            REDUCER_TOPIC,
            start,
            n_in=565,
            n_out=565,
            state="FLOWING",
        ),
        _row(
            "local.omnimarket.other.consume.1.0.0",
            "onex.evt.omnimarket.projection-consumer-flow-applied.v1",
            start,
            n_in=0,
            n_out=0,
            state="IDLE",
        ),
    ]


def _outcomes(failing: set[str] = frozenset()) -> dict[str, str]:  # type: ignore[assignment]
    names = [
        "test_the_gate_enumerates_more_than_one_subscription_branch",
        probe.AST_GATE_TEST,
        "test_every_selected_subscription_factory_is_passed_the_consumer_group",
    ]
    for base in (
        "test_every_wiring_branch_registers_a_flow_counter_at_wiring_time",
        "test_every_wiring_branch_emits_a_zero_row_when_it_takes_nothing",
        "test_every_wiring_branch_counts_a_stalled_consumer_apart_from_a_flowing_one",
        "test_no_branch_fabricates_a_group_when_none_is_wired",
    ):
        names += [f"{base}[event_bus]", f"{base}[raw_event_projection]"]
    return {n: ("failed" if n in failing else "passed") for n in names}


def _bites(branch: str) -> dict[str, Any]:
    failing = {
        probe.AST_GATE_TEST,
        f"test_every_wiring_branch_registers_a_flow_counter_at_wiring_time[{branch}]",
        f"test_every_wiring_branch_emits_a_zero_row_when_it_takes_nothing[{branch}]",
    }
    return {
        "factory": probe.BRANCHES[branch],
        "applied": True,
        "returncode": 1,
        "outcomes": _outcomes(failing),
        "restored": True,
    }


LIVE = [f"local.group.{i}" for i in range(409)]


def _green() -> dict[str, Any]:
    return {
        "kinds": {"samples": [_sample(i) for i in range(4)]},
        "negative": {
            "clean": {"returncode": 0, "outcomes": _outcomes()},
            "mutations": {b: _bites(b) for b in probe.BRANCHES},
        },
        "cursor": {
            "pages": [
                {"row_count": 500, "row_limit": 500, "next_cursor": "40334485"},
                {"row_count": 61, "row_limit": 500, "next_cursor": None},
            ],
            "terminated": True,
            "second_page_differs": True,
            "live_groups": LIVE,
            "walked_groups": [*LIVE, "local.group.retained"],
        },
        "boot": {
            "applied_hwm_before": 271649,
            "applied_hwm_after": 271661,
            "applied_window_seconds": 90,
            "natural": {
                c: {"lines": 30000, "total": 0, "probe": 0, "natural": 0}
                for c in RECORDED_LANE.runtime_containers
            },
            "injection": {
                "offset": 271662,
                "correlation_id": "c28c28c2-c28c-4456-b263-05e789085e69",
                "validation_errors_after": 2,
                "boundary_lines": 1,
                "dlq_copies": 1,
            },
        },
    }


def _failed(rec: probe.Record) -> set[str]:
    return {c.name for c in rec.checks if not c.ok}


def test_the_grader_topics_are_the_node_contract_topics() -> None:
    contract = (
        REPO_ROOT / "src/omnibase_infra/nodes/node_board_probe_effect/contract.yaml"
    )
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))[
        "consumer_flow_topics"
    ]
    assert declared["audit_projection"] == AUDIT_TOPIC
    assert declared["publishing_reducer"] == REDUCER_TOPIC


def test_the_green_observation_passes_on_every_clause() -> None:
    rec = probe.grade(_green())
    assert rec.verdict == "pass", rec.failures
    assert rec.exit_code == 0
    assert {c.clause for c in rec.checks} == {"kinds", "negative", "cursor", "boot"}
    marker_check = next(
        c for c in rec.checks if c.name == "injected_marker_durably_on_the_dlq"
    )
    assert marker_check.evidence == f"{probe.SEAM_DLQ} messages carrying the marker: 1"


def test_an_empty_observation_cannot_pass() -> None:
    rec = probe.grade({})
    assert rec.verdict == "fail"
    assert rec.exit_code == 1
    assert all(not c.ok for c in rec.checks), [c.name for c in rec.checks if c.ok]


def _mutate(fn: Callable[[dict[str, Any]], None]) -> set[str]:
    obs = copy.deepcopy(_green())
    fn(obs)
    return _failed(probe.grade(obs))


# ---- RED cases: one property broken each -----------------------------------


def _drop_kind(group: str) -> Callable[[dict[str, Any]], None]:
    def mutate(obs: dict[str, Any]) -> None:
        obs["kinds"]["samples"] = [
            [r for r in s if r["consumer_group"] != group]
            for s in obs["kinds"]["samples"]
        ]

    return mutate


def test_red_when_the_audit_kind_emits_no_row() -> None:
    """The OMN-17214 condition: an audit-purpose subscription with no counter."""
    assert _mutate(_drop_kind(AUDIT)) >= {
        "audit_projection_consumer_present_in_every_sample",
        "audit_projection_consumer_instrumented",
    }


def test_red_when_the_publishing_reducer_emits_no_row() -> None:
    assert "publishing_reducer_present_in_every_sample" in _mutate(_drop_kind(REDUCER))


def test_red_when_a_kind_is_missing_from_one_sample_only() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["kinds"]["samples"][2] = [
            r for r in obs["kinds"]["samples"][2] if r["consumer_group"] != AUDIT
        ]

    assert _mutate(mutate) == {"audit_projection_consumer_present_in_every_sample"}


def test_red_when_a_kind_row_is_unknown_with_null_counters() -> None:
    """A gap row (UNKNOWN, NULL counters) is a row, but not an instrumented one."""

    def mutate(obs: dict[str, Any]) -> None:
        for s in obs["kinds"]["samples"]:
            for r in s:
                if r["consumer_group"] == AUDIT:
                    r.update(flow_state="UNKNOWN", messages_in=None, messages_out=None)

    failed = _mutate(mutate)
    assert "audit_projection_consumer_instrumented" in failed
    assert "audit_projection_consumer_messages_in_counted" in failed


def test_red_when_the_reducer_publishes_are_not_attributed() -> None:
    """The other OMN-17214 half: reducer in=N out=0 read as STALLED."""

    def mutate(obs: dict[str, Any]) -> None:
        for s in obs["kinds"]["samples"]:
            for r in s:
                if r["consumer_group"] == REDUCER:
                    r.update(messages_out=0, flow_state="STALLED")

    assert _mutate(mutate) == {"publishing_reducer_messages_out_counted"}


def test_red_when_the_row_is_retained_but_not_live() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        for s in obs["kinds"]["samples"]:
            for r in s:
                r["window_start"] = "2026-09-19T12:00:00+00:00"

    assert _mutate(mutate) >= {
        "audit_projection_consumer_window_advances",
        "publishing_reducer_window_advances",
    }


def test_a_version_bump_of_a_named_consumer_still_matches() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        for s in obs["kinds"]["samples"]:
            for r in s:
                if r["consumer_group"] == REDUCER:
                    r["consumer_group"] = (
                        "local.omnimarket.projection_consumer_flow.consume.1.0.2"
                    )

    assert _mutate(mutate) == set()


def test_red_when_a_live_group_is_unreachable() -> None:
    """The OMN-17215 condition: a group the table has, the exposure cannot reach."""

    def mutate(obs: dict[str, Any]) -> None:
        obs["cursor"]["walked_groups"] = obs["cursor"]["walked_groups"][50:]

    assert _mutate(mutate) == {"every_live_group_reachable"}


def test_red_when_a_truncated_page_carries_no_cursor() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["cursor"]["pages"] = [
            {"row_count": 500, "row_limit": 500, "next_cursor": None}
        ]

    assert "truncated_pages_carry_a_cursor" in _mutate(mutate)


@pytest.mark.parametrize("proven", [True, False])
def test_full_final_page_requires_measured_end_proof(proven: bool) -> None:
    obs = _green()
    proof = {
        "since": "9",
        "beyond_row_count": 0,
        "reread_next_cursor": None,
        "proven": proven,
    }
    obs["cursor"]["pages"] = [
        {
            "row_count": 500,
            "row_limit": 500,
            "next_cursor": None,
            "end_proof": proof,
        }
    ]
    rec = probe.grade(obs)
    check = next(c for c in rec.checks if c.name == "truncated_pages_carry_a_cursor")
    assert check.ok is proven
    assert _failed(rec) == (set() if proven else {check.name})
    assert check.evidence == (
        f"pages at row_limit with a null next_cursor: {[] if proven else [0]}"
        f"; full final page proven the end by a since= read past it: {proof}"
    )


def test_red_when_the_walk_does_not_terminate() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["cursor"]["terminated"] = False

    assert _mutate(mutate) == {"walk_terminates"}


def test_red_when_the_cursor_does_not_advance() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["cursor"]["second_page_differs"] = False

    assert _mutate(mutate) == {"since_advances"}


def test_red_when_the_live_window_is_empty() -> None:
    """An empty live set would make 'nothing unreachable' vacuous."""

    def mutate(obs: dict[str, Any]) -> None:
        obs["cursor"]["live_groups"] = []

    assert _mutate(mutate) >= {"live_window_is_non_empty", "every_live_group_reachable"}


def test_red_when_the_negative_test_does_not_pass_clean() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["negative"]["clean"] = {
            "returncode": 1,
            "outcomes": _outcomes({probe.AST_GATE_TEST}),
        }

    assert "tests_pass_on_this_checkout" in _mutate(mutate)


def test_red_when_a_mutation_does_not_bite() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["negative"]["mutations"]["raw_event_projection"]["outcomes"] = _outcomes()

    assert _mutate(mutate) == {
        "mutation_raw_event_projection_bites_its_own_branch",
        "mutation_raw_event_projection_fails_the_ast_gate",
    }


def test_red_when_a_mutation_bites_the_wrong_branch() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        run = obs["negative"]["mutations"]["event_bus"]
        run["outcomes"][
            "test_no_branch_fabricates_a_group_when_none_is_wired[raw_event_projection]"
        ] = "failed"

    assert _mutate(mutate) == {"mutation_event_bus_is_branch_specific"}


def test_red_when_the_mutated_module_errors_everything() -> None:
    """Every case erroring 'bites' -- the other branch passing is what refutes it."""

    def mutate(obs: dict[str, Any]) -> None:
        run = obs["negative"]["mutations"]["event_bus"]
        run["outcomes"] = dict.fromkeys(run["outcomes"], "error")

    assert "mutation_event_bus_is_branch_specific" in _mutate(mutate)


def test_red_when_the_mutation_could_not_be_applied_or_restored() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["negative"]["mutations"]["event_bus"].update(applied=False, restored=False)

    assert _mutate(mutate) >= {
        "mutation_event_bus_bites_its_own_branch",
        "mutation_event_bus_restored",
    }


def test_red_when_no_applied_event_arrived() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["boot"]["applied_hwm_after"] = obs["boot"]["applied_hwm_before"]

    assert _mutate(mutate) == {"applied_event_on_this_boot"}


def test_red_on_a_natural_validation_error() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        obs["boot"]["natural"][RECORDED_LANE.runtime_containers[0]].update(
            total=2, natural=2
        )

    assert _mutate(mutate) == {"zero_natural_stall_alert_validation_errors"}


def test_red_when_the_seam_did_not_observe_the_injection() -> None:
    """A zero from a dead probe: the injected payload was not seen."""

    def mutate(obs: dict[str, Any]) -> None:
        obs["boot"]["injection"].update(
            validation_errors_after=0, boundary_lines=0, dlq_copies=0
        )

    assert _mutate(mutate) == {
        "seam_raised_a_validation_error_after_the_publish",
        "seam_dead_lettered_the_injected_correlation",
        "injected_marker_durably_on_the_dlq",
    }


def test_red_when_the_logs_were_not_read() -> None:
    def mutate(obs: dict[str, Any]) -> None:
        del obs["boot"]["natural"][RECORDED_LANE.runtime_containers[1]]

    assert "runtime_logs_read" in _mutate(mutate)


# ---- real bytes -------------------------------------------------------------


def _lines(name: str) -> list[str]:
    return (FIXTURES / name).read_text(encoding="utf-8").splitlines()


def test_errors_this_probe_caused_are_attributed_to_it() -> None:
    total, own, natural = probe.natural_validation_errors(
        _lines("runtime_seam_probe_prefixed.captured.txt")
    )
    assert total > 0
    assert own == total
    assert natural == 0


def test_an_error_with_an_ordinary_correlation_counts_as_natural() -> None:
    total, own, natural = probe.natural_validation_errors(
        _lines("runtime_seam_unprefixed.captured.txt")
    )
    assert total > 0
    assert own == 0
    assert natural == total


def test_an_unpaired_error_is_never_excused() -> None:
    lines = [
        ln
        for ln in _lines("runtime_seam_probe_prefixed.captured.txt")
        if "boundary_swallow" not in ln
    ]
    total, own, natural = probe.natural_validation_errors(lines)
    assert total > 0 and own == 0 and natural == total


#: An unrelated runtime line, the kind that fills the log between a probe's
#: validation error and its boundary line on a busy lane.
_BUSY_LINE = (
    "2026-10-22 11:56:10 [INFO] omnibase_infra.runtime.service_kernel: Dispatch started"
)


def _spread(lines: list[str], gap: int) -> list[str]:
    """Put ``gap`` unrelated lines after every stall-alert validation error."""
    out: list[str] = []
    for ln in lines:
        out.append(ln)
        if probe.VALIDATION_ERROR_RE.search(ln):
            out.extend([_BUSY_LINE] * gap)
    return out


@pytest.mark.parametrize("gap", [63, 171])
def test_an_error_whose_boundary_sits_behind_a_busy_log_is_still_the_probes(
    gap: int,
) -> None:
    """OMN-17427: on the lab dev lane on 2026-10-22 the probe's boundary line
    sat 63 and 171 lines after its own validation error, and a 60-line search
    read both as natural, so C28 went red on the probe's own injection."""
    lines = _spread(_lines("runtime_seam_probe_prefixed.captured.txt"), gap)
    total, own, natural = probe.natural_validation_errors(lines)
    assert total > 0
    assert (own, natural) == (total, 0)


def test_a_natural_error_pairs_with_its_own_boundary_before_a_probe_one() -> None:
    """A wide search must not let a later probe boundary excuse a natural error."""
    natural_lines = _spread(_lines("runtime_seam_unprefixed.captured.txt"), 171)
    probe_lines = _lines("runtime_seam_probe_prefixed.captured.txt")
    total, own, natural = probe.natural_validation_errors(natural_lines + probe_lines)
    nat_total = probe.natural_validation_errors(natural_lines)[0]
    assert nat_total > 0
    assert natural == nat_total
    assert own == total - nat_total


def test_both_model_names_count() -> None:
    for name in ("Request", "Trigger"):
        line = f"x failed: ValidationError: 6 validation errors for ModelConsumerFlowStallAlert{name}"
        assert probe.natural_validation_errors([line]) == (1, 0, 1)


def test_the_probe_correlation_prefix_is_a_valid_uuid_and_recognised() -> None:
    cid = probe.probe_correlation_id()
    assert cid.startswith(probe.PROBE_CID_PREFIX)
    line = (
        "metric_name=boundary_swallow_prevented dlq_routed=true dlq_enabled=True "
        f"topic={probe.APPLIED_TOPIC} error_type=HandlerDispatchFailureError correlation_id={cid}"
    )
    match = probe.BOUNDARY_RE.search(line)
    assert match and match.group("cid") == cid


def test_high_watermark_parses_the_captured_describe_output() -> None:
    text = (FIXTURES / "rpk_describe_partitions.captured.txt").read_text(
        encoding="utf-8"
    )
    assert probe.parse_high_watermark(text) == 271676


def test_high_watermark_refuses_output_without_partitions() -> None:
    with pytest.raises(probe.ProbeInputError):
        probe.parse_high_watermark(
            "unable to request topic metadata: SASL authentication failed"
        )


# ---- clause 2 mutation against the real module ------------------------------


@pytest.mark.parametrize("branch", sorted(probe.BRANCHES))
def test_the_mutation_removes_exactly_one_registration(branch: str) -> None:
    source = (REPO_ROOT / probe.WIRING_MODULE).read_text(encoding="utf-8")
    mutated = probe._mutated_source(source, probe.BRANCHES[branch])
    assert mutated is not None
    ast.parse(mutated)
    assert (
        mutated.count("flow_counters.register(")
        == source.count("flow_counters.register(") - 1
    )
    fn = next(
        n
        for n in ast.parse(mutated).body
        if isinstance(n, ast.FunctionDef) and n.name == probe.BRANCHES[branch]
    )
    assert "flow_counters.register(" not in ast.unparse(fn)


def test_the_mutation_refuses_a_factory_that_does_not_exist() -> None:
    source = (REPO_ROOT / probe.WIRING_MODULE).read_text(encoding="utf-8")
    assert probe._mutated_source(source, "_no_such_factory") is None


def test_junit_outcomes_reads_failures_and_param_ids() -> None:
    xml = (
        '<testsuites><testsuite><testcase name="a[event_bus]"/>'
        '<testcase name="b[raw_event_projection]"><failure message="x"/></testcase>'
        '<testcase name="c"><error message="y"/></testcase></testsuite></testsuites>'
    )
    assert probe.junit_outcomes(xml) == {
        "a[event_bus]": "passed",
        "b[raw_event_projection]": "failed",
        "c": "error",
    }


# ---- could-not-look is exit 2 and still leaves a record ---------------------


def test_standalone_probe_reads_only_the_requested_lane(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        assert argv[:8] == [
            "uv",
            "run",
            "--frozen",
            "python",
            "-m",
            "omnibase_core.cli.cli_commands",
            "node",
            "node_board_probe_effect",
        ]
        request = json.loads(Path(argv[argv.index("--input") + 1]).read_text())
        contract = yaml.safe_load(Path(argv[argv.index("--contract") + 1]).read_text())
        route = next(
            r
            for r in contract["handler_routing"]["handlers"]
            if r["operation"] == "board_probe.consumer_flow"
        )
        assert contract["handler"]["module"] == route["handler"]["module"]
        assert contract["handler"]["class"] == route["handler"]["name"]
        assert request["compose_project"] == "omnibase-infra-stability"
        assert request["base_url"] == "http://projection.test"
        assert request["docker_bin"] == "fake-docker"
        assert request["samples"] == 3
        assert kwargs["timeout"] == 1800
        Path(request["record"]).write_text(
            json.dumps({"observation": {"read_ok": True, **_green()}})
        )
        return subprocess.CompletedProcess(argv, 0, "{}", "")

    assert (
        probe.main(
            [
                "--compose-project",
                "omnibase-infra-stability",
                "--base-url",
                "http://projection.test",
                "--docker-bin",
                "fake-docker",
                "--samples",
                "3",
                "--scratch",
                str(tmp_path),
            ],
            runner=runner,
        )
        == 0
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--compose-project", "omnibase-infra-stability"],
        ["--base-url", "http://projection.test"],
    ],
)
def test_standalone_probe_refuses_missing_or_invalid_lane_inputs(
    args: list[str],
) -> None:
    def unexpected_node(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pytest.fail("missing lane inputs must be refused before transport I/O")

    assert probe.main(args, runner=unexpected_node) == 2


@pytest.mark.parametrize(
    "failure", ["command", "timeout", "missing-record", "bad-json", "unreadable-lane"]
)
def test_a_lane_that_cannot_be_read_exits_2_with_a_record(
    tmp_path: Path, failure: str
) -> None:
    def runner(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        request = json.loads(Path(argv[argv.index("--input") + 1]).read_text())
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        if failure == "bad-json":
            Path(request["record"]).write_text("not json")
        elif failure == "unreadable-lane":
            Path(request["record"]).write_text(
                json.dumps(
                    {
                        "observation": {
                            "read_ok": False,
                            "read_error": "lane unavailable",
                        }
                    }
                )
            )
        return subprocess.CompletedProcess(
            argv, 1 if failure == "command" else 0, "", ""
        )

    rec_path = tmp_path / "c28.json"
    assert (
        probe.main(
            [
                "--record",
                str(rec_path),
                "--scratch",
                str(tmp_path),
                "--compose-project",
                "foreign",
                "--base-url",
                "http://projection.test",
            ],
            runner=runner,
        )
        == 2
    )
    assert json.loads(rec_path.read_text())["verdict"] == "could_not_look"


def test_replay_of_the_green_observation_exits_0(tmp_path: Path) -> None:
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps(_green()), encoding="utf-8")
    rec_path = tmp_path / "rec.json"
    assert probe.main(["--replay", str(obs), "--record", str(rec_path)]) == 0
    assert json.loads(rec_path.read_text(encoding="utf-8"))["verdict"] == "pass"


# ---- the exit code is the verdict: 0 holds, 1 fails, 2 could not look --------
#
# These pin the literals, never probe.EXIT_*: the workflow step and the board
# read the process exit code, so a constant moved off 0/1/2 must fail here.

PROBE_SCRIPT = REPO_ROOT / "scripts" / "ci" / "c28_consumer_flow_probe.py"


def _run_probe_process(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run the probe as the workflow does, so the returncode is the process exit."""
    return subprocess.run(
        [sys.executable, str(PROBE_SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _replay(tmp_path: Path, obs: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    obs_path = tmp_path / "obs.json"
    obs_path.write_text(json.dumps(obs), encoding="utf-8")
    return _run_probe_process(
        ["--replay", str(obs_path), "--record", str(tmp_path / "rec.json")]
    )


def test_the_exit_constants_are_the_documented_literals() -> None:
    assert (probe.EXIT_OK, probe.EXIT_FINDINGS, probe.EXIT_INPUT) == (0, 1, 2)


def test_the_process_exits_0_when_every_clause_holds(tmp_path: Path) -> None:
    done = _replay(tmp_path, _green())
    assert done.returncode == 0, done.stderr
    assert (
        json.loads((tmp_path / "rec.json").read_text(encoding="utf-8"))["verdict"]
        == "pass"
    )


def test_red_process_exits_1_when_a_named_kind_has_no_instrumented_row(
    tmp_path: Path,
) -> None:
    obs = copy.deepcopy(_green())
    _drop_kind(AUDIT)(obs)
    done = _replay(tmp_path, obs)
    assert done.returncode == 1, done.stderr
    assert (
        json.loads((tmp_path / "rec.json").read_text(encoding="utf-8"))["verdict"]
        == "fail"
    )


def test_red_process_exits_1_when_a_live_group_is_unreachable(tmp_path: Path) -> None:
    obs = copy.deepcopy(_green())
    obs["cursor"]["walked_groups"] = obs["cursor"]["walked_groups"][50:]
    done = _replay(tmp_path, obs)
    assert done.returncode == 1, done.stderr
    assert "every_live_group_reachable" in done.stderr


def test_red_process_exits_1_on_an_empty_observation(tmp_path: Path) -> None:
    assert _replay(tmp_path, {}).returncode == 1


def test_red_main_returns_1_for_a_failed_grade(tmp_path: Path) -> None:
    obs = copy.deepcopy(_green())
    _drop_kind(REDUCER)(obs)
    obs_path = tmp_path / "obs.json"
    obs_path.write_text(json.dumps(obs), encoding="utf-8")
    code = probe.main(
        ["--replay", str(obs_path), "--record", str(tmp_path / "rec.json")]
    )
    assert code == 1


def test_the_process_exits_2_when_the_replay_file_is_missing(tmp_path: Path) -> None:
    rec_path = tmp_path / "rec.json"
    done = _run_probe_process(
        ["--replay", str(tmp_path / "absent.json"), "--record", str(rec_path)]
    )
    assert done.returncode == 2, done.stderr
    assert json.loads(rec_path.read_text(encoding="utf-8"))["verdict"] == (
        "could_not_look"
    )


def test_the_process_exits_2_when_the_replay_file_is_not_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")
    done = _run_probe_process(
        ["--replay", str(bad), "--record", str(tmp_path / "rec.json")]
    )
    assert done.returncode == 2, done.stderr


def test_the_process_exits_2_when_the_replay_is_not_an_object(tmp_path: Path) -> None:
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    done = _run_probe_process(
        ["--replay", str(arr), "--record", str(tmp_path / "rec.json")]
    )
    assert done.returncode == 2, done.stderr


# ---- the workflow ------------------------------------------------------------


def test_the_workflow_runs_the_probe_beside_the_resolved_lane() -> None:
    """OMN-19894: the runner is the resolved lane's declared docker_runs_on."""
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = wf["jobs"]["c28-consumer-flow"]
    assert " ".join(str(job["runs-on"]).split()) == (
        "${{ github.event.repository.private && ( fromJSON(needs.resolve-lane.outputs.docker_runs_on) ) || fromJSON('[\"ubuntu-latest\"]') }}"
    )
    assert " ".join(str(wf["jobs"]["resolve-lane"]["runs-on"]).split()) == (
        "${{ github.event.repository.private && ( fromJSON(vars.LAB_PROBE_RUNS_ON_JSON) ) || fromJSON('[\"ubuntu-latest\"]') }}"
    )
    assert job["name"] == "C28 consumer flow (stability lane)"
    triggers = wf[True] if True in wf else wf["on"]
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    assert "pull_request" not in triggers
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "omnibase_core.cli.cli_commands node node_board_probe_effect" in runs
    assert "scripts/ci/c28_consumer_flow_probe.py" not in runs
    uploads = [
        s
        for s in job["steps"]
        if str(s.get("uses", "")).startswith("actions/upload-artifact")
    ]
    assert uploads and uploads[0]["with"]["name"] == "c28-consumer-flow"
    assert uploads[0].get("if") == "always()"


class _RecordedSeamDlqLane:
    def __init__(self, recorded_response: dict[str, Any]) -> None:
        self.recorded_response = recorded_response
        # Recorded on the base compose project (OMN-17427); OMN-21485 derives
        # the containers from the graded lane's project.
        self.containers = ModelConsumerFlowLane.from_compose_project("omnibase-infra")

    def logs(self, container: str, *, since: str) -> list[str]:
        return self.recorded_response["runtime_log_lines"][container]

    def high_watermark(self, topic: str) -> int:
        if topic != probe.SEAM_DLQ:
            raise AssertionError(f"Unexpected high-watermark topic: {topic}")
        return self.recorded_response["recorded_seam_dlq_hwm"][1]

    def rpk(self, *args: str, stdin: str | None = None, timeout: float = 60.0) -> str:
        if (
            args
            != (
                "topic",
                "consume",
                probe.SEAM_DLQ,
                "-o",
                "7:8",
                "-f",
                "%o\\t%v\\n",
            )
            or stdin is not None
        ):
            raise AssertionError(f"Unexpected rpk invocation: {args}")
        record = self.recorded_response["seam_dlq_record"]
        return f"{record['offset']}\t{record['value']}\n"

    def monotonic(self) -> float:
        return 0.0

    def sleep(self, _: float) -> None:
        raise AssertionError("The recorded replay must finish on the first pass")


@pytest.mark.live_contact("tests/ci/fixtures/c28_seam_dlq_marker_omn17427.json")
@pytest.mark.parametrize("collector", ["script", "node"])
@pytest.mark.parametrize("project", ["omnibase-infra", "omnibase-infra-stability"])
def test_recorded_dev_lane_marker_is_counted_on_the_seam_dlq(
    recorded_response: dict[str, Any], collector: str, project: str
) -> None:
    from omnibase_infra.nodes.node_board_probe_effect.handlers import (
        _consumer_flow_collection,
    )

    # OMN-17427: replay the seam DLQ marker missed by C28 run 37903397118.
    recorded_injection = recorded_response["recorded_injection"]
    assert recorded_injection["dlq_copies"] == 0
    boundary_line = next(
        line
        for line in recorded_response["runtime_log_lines"]["omninode-runtime"]
        if "metric_name=boundary_swallow_prevented" in line
    )
    assert f"dlq_topic={probe.SEAM_DLQ}" in boundary_line
    assert f"correlation_id={recorded_injection['correlation_id']}" in boundary_line

    lane = _RecordedSeamDlqLane(recorded_response)
    lane.containers = ModelConsumerFlowLane.from_compose_project(project)
    lane.recorded_response = {
        **recorded_response,
        "runtime_log_lines": dict(
            zip(
                lane.containers.runtime_containers,
                (
                    recorded_response["runtime_log_lines"][c]
                    for c in RECORDED_LANE.runtime_containers
                ),
                strict=True,
            )
        ),
    }
    injection_subset = {
        key: recorded_injection[key]
        for key in ("marker", "correlation_id", "published_at", "offset")
    }
    observe_injection = {
        "script": probe.observe_injection,
        "node": _consumer_flow_collection.observe_injection,
    }[collector]
    result = observe_injection(
        lane,
        injection_subset,
        recorded_response["recorded_seam_dlq_hwm"][0],
        wait_seconds=0,
    )
    assert result["dlq_copies"] == 1
    assert (
        result["validation_errors_after"]
        == recorded_injection["validation_errors_after"]
        == 2
    )
    assert result["boundary_lines"] == recorded_injection["boundary_lines"] == 1
    assert result["seam_dlq_before"] == 7
    assert result["seam_dlq_after"] == 8

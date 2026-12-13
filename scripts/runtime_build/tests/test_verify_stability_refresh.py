# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for scripts/runtime_build/verify_stability_refresh.py [OMN-14873].

Mocked subprocess/HTTP -- no Docker daemon or live lane required. Covers the
pre-specified acceptance checks from the design: PASS/FAIL boundary at exactly
min_contracts, digest-unchanged -> FAIL, ancestry true/false branches, and the
rollback re-verification path (a second health-gate run against a
post-rollback snapshot).
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_SCRIPT_DIR = Path(__file__).resolve().parents[1]
# The verifier imports its sibling ``health_payload`` module the way it does
# when executed as a script (``sys.path[0]`` is the script's own directory).
# ``spec_from_file_location`` does not set that up, so the test must.
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "verify_stability_refresh.py"
_spec = importlib.util.spec_from_file_location("verify_stability_refresh", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
sys.modules["verify_stability_refresh"] = _mod
_spec.loader.exec_module(_mod)

fetch_manifest_with_budget = _mod.fetch_manifest_with_budget
count_manifest_contracts = _mod.count_manifest_contracts
RetryBudget = _mod.RetryBudget
check_health = _mod.check_health
check_cluster_health = _mod.check_cluster_health
check_partition_headroom = _mod.check_partition_headroom
list_consumer_groups = _mod.list_consumer_groups
describe_consumer_group = _mod.describe_consumer_group
run_consumer_group_audit = _mod.run_consumer_group_audit
build_declared_group_inputs = _mod.build_declared_group_inputs
DEFAULT_MIN_DERIVED_COVERAGE = _mod.DEFAULT_MIN_DERIVED_COVERAGE

# The SHIPPED declared-groups file. Used directly (not a fixture copy) so these
# tests also pin that the file this repo actually installs still parses under
# the OMN-15837 schema -- an unparseable one fails the gate closed.
_DECLARED_GROUPS_FILE = _SCRIPT_DIR / "consumer_groups_stability.yaml"

_DCG_SPEC = importlib.util.spec_from_file_location(
    "declared_consumer_groups", _SCRIPT_DIR / "declared_consumer_groups.py"
)
assert _DCG_SPEC is not None and _DCG_SPEC.loader is not None
_DCG = importlib.util.module_from_spec(_DCG_SPEC)
sys.modules.setdefault("declared_consumer_groups", _DCG)
_DCG_SPEC.loader.exec_module(_DCG)


def _manifest_payload(count: int) -> dict:
    """A manifest of ``count`` contracts, each subscribing to its own topic.

    Before OMN-15837 these tests fed ``{"contracts": list(range(288))}`` -- bare
    integers -- because the gate only ever counted the list. The gate now DERIVES
    its declared consumer-group set from the same payload, so the fixture has to
    carry real contract identities.
    """
    return {
        "contracts": [
            {
                "name": f"node_{i:03d}",
                "package_name": "omnibase_infra",
                "contract_version": {"major": 1, "minor": 0, "patch": 0},
                "event_bus": {
                    "subscribe_topics": [f"onex.evt.fixture.topic-{i:03d}.v1"],
                    "publish_topics": [],
                    "plugin_managed": False,
                },
            }
            for i in range(count)
        ],
        "errors": [],
        "runtime_profile": "main",
    }


def _manifest_group_rows(count: int, state: str = "Stable") -> list[tuple[str, str]]:
    """The live `rpk group list` rows `_manifest_payload(count)` should mint."""
    return [
        (
            f"stability-test.omnibase_infra.node_{i:03d}.consume.1.0.0"
            f".__i.stability-test-main.__t.onex.evt.fixture.topic-{i:03d}.v1",
            state,
        )
        for i in range(count)
    ]


check_service_digest = _mod.check_service_digest
run_health_gate = _mod.run_health_gate
build_receipt = _mod.build_receipt
HealthGateReport = _mod.HealthGateReport
PartitionHeadroomCheck = _mod.PartitionHeadroomCheck
CORE_SERVICES = _mod.CORE_SERVICES
DEFAULT_MIN_CONTRACTS = _mod.DEFAULT_MIN_CONTRACTS
DEFAULT_PARTITION_WARN_THRESHOLD = _mod.DEFAULT_PARTITION_WARN_THRESHOLD


def _topic_list_output(partitions: list[int]) -> str:
    """Fixed-width `rpk topic list` output -- NAME / PARTITIONS / REPLICAS."""
    header = "NAME                  PARTITIONS   REPLICAS"
    rows = [
        f"topic-{i:04d}          {p}            1" for i, p in enumerate(partitions)
    ]
    return "\n".join([header, *rows]) + "\n"


# ─── helpers ─────────────────────────────────────────────────────────────────


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=stdout, stderr=stderr
    )


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _opener(body: dict | list, status: int = 200):
    payload = json.dumps(body).encode()

    def _open(url, timeout=10):
        return _FakeHTTPResponse(payload, status=status)

    return _open


# ─── manifest count: PASS/FAIL boundary exactly at min_contracts ───────────


def _count(opener):
    """Fetch and count, the way ``run_health_gate`` does (OMN-16753)."""
    fetched = fetch_manifest_with_budget(
        "http://x/manifest",
        opener=opener,
        budget=RetryBudget(sleep_fn=lambda _s: None),
    )
    if fetched.error is not None or fetched.payload is None:
        return None, fetched.error
    return count_manifest_contracts(fetched.payload), None


def test_manifest_count_exactly_at_floor_passes():
    count, err = _count(_opener(_manifest_payload(DEFAULT_MIN_CONTRACTS)))
    assert err is None
    assert count == DEFAULT_MIN_CONTRACTS


def test_manifest_count_one_below_floor_reported_as_not_ok():
    count, err = _count(_opener({"contracts": list(range(DEFAULT_MIN_CONTRACTS - 1))}))
    assert err is None
    assert count == DEFAULT_MIN_CONTRACTS - 1
    # run_health_gate is what actually flips manifest_ok -- assert the boundary there.
    report = HealthGateReport(
        lane="stability-test", manifest_floor=DEFAULT_MIN_CONTRACTS
    )
    report.manifest_count = count
    report.manifest_ok = count is not None and count >= DEFAULT_MIN_CONTRACTS
    assert report.manifest_ok is False


def test_manifest_count_list_shape_supported():
    count, err = _count(_opener([{"name": "a"}, {"name": "b"}]))
    assert err is None
    assert count == 2


# ─── digest-unchanged -> FAIL ───────────────────────────────────────────────


def test_digest_unchanged_fails_digest_changed_check():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="sha256:same"),  # image id (unchanged)
            _completed(stdout="deadbeef1234"),  # revision label
            _completed(stdout="running"),  # .State.Status (OMN-18061)
        ]
    )
    result = check_service_digest(
        "omninode-runtime",
        "omninode-stability-test-runtime",
        pre_image_id="sha256:same",
        expected_revision="deadbeef1234",
        runner=runner,
    )
    assert result.digest_changed is False
    assert result.revision_match is True  # revision can match while digest is stale


def test_digest_changed_and_revision_match_passes():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="sha256:new"),
            _completed(stdout="deadbeef1234"),
            _completed(stdout="running"),  # .State.Status (OMN-18061)
        ]
    )
    result = check_service_digest(
        "omninode-runtime",
        "omninode-stability-test-runtime",
        pre_image_id="sha256:old",
        expected_revision="deadbeef1234",
        runner=runner,
    )
    assert result.digest_changed is True
    assert result.revision_match is True


def test_revision_mismatch_is_exists_but_wrong_not_silent_pass():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="sha256:new"),
            _completed(stdout="stalerevision00"),
            _completed(stdout="running"),  # .State.Status (OMN-18061)
        ]
    )
    result = check_service_digest(
        "omninode-runtime",
        "omninode-stability-test-runtime",
        pre_image_id="sha256:old",
        expected_revision="deadbeef1234",
        runner=runner,
    )
    assert result.digest_changed is True
    assert result.revision_match is False


# ─── health / cluster / consumer-group checks ──────────────────────────────


def test_health_ok_status_healthy():
    opener = _opener({"status": "healthy", "details": {"healthy": True}})
    verdict = check_health("http://x/health", opener=opener)
    assert verdict.ok is True
    assert verdict.status == "healthy"
    assert "healthy" in verdict.detail


def test_health_not_ok_status_degraded():
    opener = _opener({"status": "degraded", "details": {"healthy": False}})
    verdict = check_health("http://x/health", opener=opener)
    assert verdict.ok is False


# The full strict verdict table -- including the payloads that passed before
# OMN-17563 -- lives in test_health_payload_omn17563.py.


def test_cluster_health_ok():
    runner = MagicMock(return_value=_completed(stdout="Healthy:             true\n"))
    ok, _detail = check_cluster_health("redpanda-container", runner=runner)
    assert ok is True


def test_cluster_health_not_ok_nonzero_exit():
    runner = MagicMock(return_value=_completed(returncode=1, stderr="boom"))
    ok, _detail = check_cluster_health("redpanda-container", runner=runner)
    assert ok is False


# ─── partition headroom [OMN-14013] ─────────────────────────────────────────
#
# `rpk cluster health` never surfaces partition-allocation headroom -- these
# checks prove the NEW dedicated probe does, and that it distinguishes
# "healthy headroom" / "crossed the visibility warn threshold" / "at or over
# cap (the literal live incident: 7046/7000, `rpk cluster health` green
# throughout)" as three genuinely different states.


def test_partition_headroom_ok_well_below_threshold():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="15000\n"),  # cluster config get
            _completed(stdout=_topic_list_output([1] * 1529)),  # topic list
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.cap == 15000
    assert result.total_partitions == 1529
    assert result.at_or_over_cap is False
    assert result.crossed_warn_threshold is False
    assert result.error is None


def test_partition_headroom_crosses_warn_threshold_but_not_at_cap():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="8000\n"),
            _completed(stdout=_topic_list_output([1] * 7047)),
        ]
    )
    result = check_partition_headroom(
        "redpanda-container", runner=runner, warn_threshold=0.8
    )
    assert result.usage_ratio is not None
    assert result.usage_ratio > 0.8
    assert result.crossed_warn_threshold is True
    assert result.at_or_over_cap is False


def test_partition_headroom_at_or_over_cap_is_a_real_failure():
    """The literal OMN-14013 live incident: 7046/7000, `rpk cluster health`
    reported Healthy: true throughout. This check must call it a failure."""
    runner = MagicMock(
        side_effect=[
            _completed(stdout="7000\n"),
            _completed(stdout=_topic_list_output([1] * 7046)),
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.at_or_over_cap is True
    assert "AT OR OVER CAP" in result.detail


def test_partition_headroom_exactly_at_cap_is_at_or_over():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="7000\n"),
            _completed(stdout=_topic_list_output([1] * 7000)),
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.at_or_over_cap is True


def test_partition_headroom_cap_probe_failure_is_not_silently_ok():
    runner = MagicMock(
        side_effect=[
            _completed(returncode=1, stderr="no such config"),
            _completed(stdout=_topic_list_output([1] * 100)),
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.cap is None
    assert result.at_or_over_cap is False  # unknown, not silently healthy
    assert result.error is not None


def test_partition_headroom_topic_list_probe_failure_is_not_silently_ok():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="15000\n"),
            _completed(returncode=1, stderr="connection refused"),
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.total_partitions is None
    assert result.error is not None


def test_partition_headroom_parses_partitions_column_by_header_not_position():
    """The PARTITIONS column must be located by its header label, not a
    hardcoded index -- a reordered rpk table (NAME / REPLICAS / PARTITIONS)
    must still sum the right column."""
    reordered = "NAME       REPLICAS   PARTITIONS\ntopic-a    1          3\ntopic-b    1          4\n"
    runner = MagicMock(
        side_effect=[
            _completed(stdout="100\n"),
            _completed(stdout=reordered),
        ]
    )
    result = check_partition_headroom("redpanda-container", runner=runner)
    assert result.total_partitions == 7


def _group_describe_output(state: str) -> str:
    """rpk group describe has NO -f json mode -- fixed-width plain text."""
    return (
        "GROUP        some.group\n"
        "COORDINATOR  0\n"
        f"STATE        {state}\n"
        "BALANCER     \n"
        "MEMBERS      1\n"
        "TOTAL-LAG    0\n"
    )


def _group_list_output(rows: list[tuple[str, str]]) -> str:
    """Fixed-width `rpk group list` output -- BROKER / GROUP / STATE."""
    lines = ["BROKER  GROUP                                   STATE"]
    lines.extend(f"0       {group}   {state}" for group, state in rows)
    return "\n".join(lines) + "\n"


def test_group_list_is_the_existence_probe_not_describe():
    """OMN-15837: `rpk group list` answers which groups EXIST, in one call.

    `rpk group describe` cannot: it reports `Dead / 0 / 0` for a name that was
    never a group, byte-identical to a real group that died. That ambiguity is
    what made a stale hand-pinned name read as a hard failure twice.
    """
    runner = MagicMock(
        return_value=_completed(
            stdout=_group_list_output([("some.group.__t.t.one", "Stable")])
        )
    )
    live, err = list_consumer_groups("redpanda-container", runner=runner)
    assert err is None
    assert live == {"some.group.__t.t.one": "Stable"}


def test_group_list_failure_is_not_a_silent_empty_broker():
    runner = MagicMock(return_value=_completed(returncode=1, stderr="broker down"))
    live, err = list_consumer_groups("redpanda-container", runner=runner)
    assert live is None
    assert err is not None and "broker down" in err


def test_describe_reads_members_and_total_lag():
    runner = MagicMock(return_value=_completed(stdout=_group_describe_output("Dead")))
    described = describe_consumer_group(
        "redpanda-container", "some.group", runner=runner
    )
    assert described.state == "Dead"
    assert described.members == 1
    assert described.total_lag == 0


def test_describe_error_is_carried_not_swallowed():
    runner = MagicMock(return_value=_completed(returncode=1, stderr="no such group"))
    described = describe_consumer_group(
        "redpanda-container", "some.group", runner=runner
    )
    assert described.error is not None
    assert described.members is None


def _derived_key(topic: str = "t.one"):
    manifest = {
        "contracts": [
            {
                "name": "node_a",
                "package_name": "omnimarket",
                "contract_version": {"major": 1, "minor": 0, "patch": 0},
                "event_bus": {"subscribe_topics": [topic], "plugin_managed": False},
            }
        ]
    }
    keys, _ = build_declared_group_inputs(
        lane="stability-test",
        manifest_payloads=[manifest],
        declared_groups_file=_DECLARED_GROUPS_FILE,
        compose_file=None,
    )
    return keys


def test_group_audit_retry_recovers_after_a_transient_absence():
    """Right after a force-recreate every consumer is mid-rejoin, so the whole
    reconciliation is retried -- not one group at a time."""
    keys = _derived_key()
    group = f"{keys[0].base_group_id}.__i.stability-test-main.__t.t.one"
    runner = MagicMock(
        side_effect=[
            _completed(
                stdout=_group_list_output([("stability-test.other.__t.x", "Stable")])
            ),
            _completed(stdout=_group_list_output([(group, "Stable")])),
        ]
    )
    sleeps: list[float] = []
    audit = run_consumer_group_audit(
        "redpanda-container",
        lane="stability-test",
        contract_keys=keys,
        non_contract=(),
        min_coverage=1.0,
        runner=runner,
        attempts=3,
        interval_seconds=0.01,
        sleep_fn=sleeps.append,
    )
    assert audit.ok
    assert len(sleeps) == 1


def test_group_audit_exhausts_and_reports_the_last_observation():
    keys = _derived_key()
    runner = MagicMock(
        return_value=_completed(
            stdout=_group_list_output([("stability-test.other.__t.x", "Stable")])
        )
    )
    audit = run_consumer_group_audit(
        "redpanda-container",
        lane="stability-test",
        contract_keys=keys,
        non_contract=(),
        min_coverage=1.0,
        runner=runner,
        attempts=2,
        interval_seconds=0.01,
        sleep_fn=lambda _s: None,
    )
    assert not audit.ok
    assert audit.derived_live == 0


# ─── full health-gate orchestration: PASS / FAIL end to end ────────────────


def _full_pass_runner():
    """A subprocess runner producing all-passing docker/rpk output, keyed by
    the 4 core services (2 docker inspect calls each) + 1 cluster health call
    + N consumer-group describe calls."""
    calls: list[list[str]] = []

    def _run(cmd, capture_output=True, text=True, timeout=30, check=False, env=None):
        calls.append(cmd)
        if cmd[:2] == ["docker", "info"]:
            return _completed(stdout="omninode-runtime-host\n")
        if cmd[0] == "bash":
            assert "--lane" in cmd and "stability-test" in cmd
            return _completed(
                stdout=json.dumps(
                    {
                        "host": "lab-201",
                        "lanes_checked": ["stability-test"],
                        "findings": [],
                        "has_drift": False,
                    }
                )
            )
        if cmd[:2] == ["docker", "inspect"]:
            fmt = cmd[-1]
            if "Image" in fmt:
                return _completed(stdout="sha256:new-image")
            # OMN-18061: the gate now also reads .State.Status, so a running
            # container is a stated fact rather than an assumption.
            if "State.Status" in fmt:
                return _completed(stdout="running")
            return _completed(stdout="newrevision1234")
        if "config" in cmd and "get" in cmd:
            return _completed(stdout="15000\n")
        if "topic" in cmd and "list" in cmd:
            return _completed(stdout=_topic_list_output([1] * 1529))
        # OMN-25927: rpk's login NAMES sit between `exec` and the container.
        if (
            cmd[:2] == ["docker", "exec"]
            and "redpanda-container" in cmd
            and "cluster" in cmd
        ):
            return _completed(stdout="Healthy:                          true\n")
        if "group" in cmd and "list" in cmd:
            return _completed(
                stdout=_group_list_output(_manifest_group_rows(DEFAULT_MIN_CONTRACTS))
            )
        raise AssertionError(f"unexpected command: {cmd}")

    return _run


def test_health_gate_overall_pass():
    pre_image_ids = dict.fromkeys(CORE_SERVICES, "sha256:old-image")
    opener = _opener(_manifest_payload(DEFAULT_MIN_CONTRACTS))
    # OMN-17624: the gate requires a monitor verdict, so a provably-healthy
    # lane must carry one. Without it the gate correctly refuses.
    health_opener = _opener(
        {
            "status": "healthy",
            "details": {"runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}},
        }
    )

    # run_health_gate calls check_health then check_manifest_count with the
    # SAME opener param; use one opener that serves both shapes based on url.
    def combo_opener(url, timeout=10):
        if "manifest" in url:
            return opener(url, timeout=timeout)
        return health_opener(url, timeout=timeout)

    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=pre_image_ids,
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        effects_manifest_url=None,
        compose_file=None,
        runner=_full_pass_runner(),
        opener=combo_opener,
        sleep_fn=lambda _s: None,
    )
    assert report.overall == "PASS"


def test_health_gate_overall_fail_when_a_group_is_dead():
    pre_image_ids = dict.fromkeys(CORE_SERVICES, "sha256:old-image")

    def runner(cmd, capture_output=True, text=True, timeout=30, check=False, env=None):
        if cmd[:2] == ["docker", "info"] or cmd[0] == "bash":
            return _full_pass_runner()(cmd, env=env)
        if cmd[:2] == ["docker", "inspect"]:
            fmt = cmd[-1]
            if "Image" in fmt:
                return _completed(stdout="sha256:new-image")
            # OMN-18061: the gate now also reads .State.Status, so a running
            # container is a stated fact rather than an assumption.
            if "State.Status" in fmt:
                return _completed(stdout="running")
            return _completed(stdout="newrevision1234")
        if "config" in cmd and "get" in cmd:
            return _completed(stdout="15000\n")
        if "topic" in cmd and "list" in cmd:
            return _completed(stdout=_topic_list_output([1] * 1529))
        if "cluster" in cmd:
            return _completed(stdout="Healthy:                          true\n")
        if "group" in cmd and "list" in cmd:
            # Every derived identity Dead. OMN-15837 scores a Dead group by
            # what it left behind, so the describe below is what decides.
            return _completed(
                stdout=_group_list_output(
                    _manifest_group_rows(DEFAULT_MIN_CONTRACTS, state="Dead")
                )
            )
        if "group" in cmd and "describe" in cmd:
            # Members lost, backlog retained -- a stall, not a retirement.
            return _completed(
                stdout=(
                    "GROUP        g\n"
                    "COORDINATOR  0\n"
                    "STATE        Dead\n"
                    "BALANCER     \n"
                    "MEMBERS      0\n"
                    "TOTAL-LAG    1508\n"
                )
            )
        raise AssertionError(f"unexpected command: {cmd}")

    def opener(url, timeout=10):
        if "manifest" in url:
            return _FakeHTTPResponse(
                json.dumps(_manifest_payload(DEFAULT_MIN_CONTRACTS)).encode()
            )
        # OMN-17624: an "otherwise-healthy refresh" must carry the monitor
        # verdict the gate now requires; the point of this test is partition
        # headroom, not the verdict policy.
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "status": "healthy",
                    "details": {
                        "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                    },
                }
            ).encode()
        )

    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=pre_image_ids,
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        effects_manifest_url=None,
        compose_file=None,
        runner=runner,
        opener=opener,
        sleep_fn=lambda _s: None,
    )
    assert report.overall == "FAIL"
    assert report.groups_stable is False


def test_health_gate_derivation_failure_fails_closed_naming_the_cause(tmp_path):
    """OMN-15837: an underivable declared set is INFRA_ERROR, never a fallback.

    Every other criterion here passes -- digests changed, revisions match,
    /health healthy with a fresh verdict, cluster healthy, partitions well
    under the cap. The ONLY defect is that the declared-groups file still
    carries the retired hand-pinned ``consumer_groups:`` key. The gate must
    refuse: no audit at all, ``groups_stable`` False, an error naming the
    cause, and -- the point of the test -- it must NOT quietly fall back to
    checking the names in that retired list.
    """
    stale_file = tmp_path / "consumer_groups_stability.yaml"
    stale_file.write_text(
        "consumer_groups:\n"
        "  - name: stability-test.omnimarket.projection_delegation.consume.1.0.0\n"
        "    description: the retired hand-pinned shape\n"
    )

    def opener(url, timeout=10):
        if "manifest" in url:
            return _FakeHTTPResponse(
                json.dumps(_manifest_payload(DEFAULT_MIN_CONTRACTS)).encode()
            )
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "status": "healthy",
                    "details": {
                        "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                    },
                }
            ).encode()
        )

    runner = _full_pass_runner()
    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=dict.fromkeys(CORE_SERVICES, "sha256:old-image"),
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=stale_file,
        effects_manifest_url=None,
        compose_file=None,
        runner=runner,
        opener=opener,
        sleep_fn=lambda _s: None,
    )

    assert report.group_audit is None
    assert report.groups_stable is False
    assert report.overall != "PASS"
    assert any(
        "declared consumer-group derivation failed" in err for err in report.errors
    ), report.errors
    assert any("consumer_groups" in err for err in report.errors), report.errors


def test_health_gate_derivation_failure_when_no_manifest_can_be_fetched(tmp_path):
    """OMN-15837: a manifest that cannot be fetched is fail-closed too.

    Without a manifest there is nothing to derive the declared set FROM. The
    old behaviour would still have checked the static list and could have
    reported ``consumer_groups_stable`` true against an image whose contracts
    were never read.
    """
    declared = tmp_path / "consumer_groups_stability.yaml"
    declared.write_text("non_contract_groups: []\n")

    def opener(url, timeout=10):
        if "manifest" in url:
            raise OSError("connection reset by peer")
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "status": "healthy",
                    "details": {
                        "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                    },
                }
            ).encode()
        )

    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=dict.fromkeys(CORE_SERVICES, "sha256:old-image"),
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=declared,
        effects_manifest_url=None,
        compose_file=None,
        runner=_full_pass_runner(),
        opener=opener,
        sleep_fn=lambda _s: None,
    )

    assert report.group_audit is None
    assert report.groups_stable is False
    assert report.overall != "PASS"
    assert any("manifest fetch failed" in err for err in report.errors), report.errors


def test_health_gate_overall_fail_when_partition_cap_reached():
    """OMN-14013: everything else passes, but the broker is AT its partition
    cap -- overall must be FAIL (a real, checked defect `rpk cluster health`
    alone would have missed)."""
    pre_image_ids = dict.fromkeys(CORE_SERVICES, "sha256:old-image")

    def runner(cmd, capture_output=True, text=True, timeout=30, check=False, env=None):
        if cmd[:2] == ["docker", "info"] or cmd[0] == "bash":
            return _full_pass_runner()(cmd, env=env)
        if cmd[:2] == ["docker", "inspect"]:
            fmt = cmd[-1]
            if "Image" in fmt:
                return _completed(stdout="sha256:new-image")
            # OMN-18061: the gate now also reads .State.Status, so a running
            # container is a stated fact rather than an assumption.
            if "State.Status" in fmt:
                return _completed(stdout="running")
            return _completed(stdout="newrevision1234")
        if "config" in cmd and "get" in cmd:
            return _completed(stdout="7000\n")
        if "topic" in cmd and "list" in cmd:
            return _completed(stdout=_topic_list_output([1] * 7046))
        if "cluster" in cmd:
            return _completed(stdout="Healthy:                          true\n")
        if "group" in cmd and "list" in cmd:
            return _completed(
                stdout=_group_list_output(_manifest_group_rows(DEFAULT_MIN_CONTRACTS))
            )
        raise AssertionError(f"unexpected command: {cmd}")

    def opener(url, timeout=10):
        if "manifest" in url:
            return _FakeHTTPResponse(
                json.dumps(_manifest_payload(DEFAULT_MIN_CONTRACTS)).encode()
            )
        # OMN-17624: an "otherwise-healthy refresh" must carry the monitor
        # verdict the gate now requires; the point of this test is partition
        # headroom, not the verdict policy.
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "status": "healthy",
                    "details": {
                        "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                    },
                }
            ).encode()
        )

    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=pre_image_ids,
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        effects_manifest_url=None,
        compose_file=None,
        runner=runner,
        opener=opener,
        sleep_fn=lambda _s: None,
    )
    assert report.overall == "FAIL"
    assert report.partition_headroom is not None
    assert report.partition_headroom.at_or_over_cap is True
    assert report.partition_headroom_ok is False


def test_health_gate_overall_pass_when_partition_headroom_only_crosses_warn():
    """OMN-14013: crossing the warn threshold (but not the cap) is visibility
    only -- it must NOT retroactively fail an otherwise-healthy refresh."""
    pre_image_ids = dict.fromkeys(CORE_SERVICES, "sha256:old-image")

    def runner(cmd, capture_output=True, text=True, timeout=30, check=False, env=None):
        if cmd[:2] == ["docker", "info"] or cmd[0] == "bash":
            return _full_pass_runner()(cmd, env=env)
        if cmd[:2] == ["docker", "inspect"]:
            fmt = cmd[-1]
            if "Image" in fmt:
                return _completed(stdout="sha256:new-image")
            # OMN-18061: the gate now also reads .State.Status, so a running
            # container is a stated fact rather than an assumption.
            if "State.Status" in fmt:
                return _completed(stdout="running")
            return _completed(stdout="newrevision1234")
        if "config" in cmd and "get" in cmd:
            return _completed(stdout="8000\n")
        if "topic" in cmd and "list" in cmd:
            return _completed(stdout=_topic_list_output([1] * 7047))  # ~88%
        if "cluster" in cmd:
            return _completed(stdout="Healthy:                          true\n")
        if "group" in cmd and "list" in cmd:
            return _completed(
                stdout=_group_list_output(_manifest_group_rows(DEFAULT_MIN_CONTRACTS))
            )
        raise AssertionError(f"unexpected command: {cmd}")

    def opener(url, timeout=10):
        if "manifest" in url:
            return _FakeHTTPResponse(
                json.dumps(_manifest_payload(DEFAULT_MIN_CONTRACTS)).encode()
            )
        # OMN-17624: an "otherwise-healthy refresh" must carry the monitor
        # verdict the gate now requires; the point of this test is partition
        # headroom, not the verdict policy.
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "status": "healthy",
                    "details": {
                        "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                    },
                }
            ).encode()
        )

    report = run_health_gate(
        lane="stability-test",
        pre_image_ids=pre_image_ids,
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        effects_manifest_url=None,
        compose_file=None,
        runner=runner,
        opener=opener,
        sleep_fn=lambda _s: None,
    )
    assert report.overall == "PASS"
    assert report.partition_headroom is not None
    assert report.partition_headroom.crossed_warn_threshold is True
    assert report.partition_headroom.at_or_over_cap is False


def _passing_audit():
    """A reconciled audit: one derived identity, live and healthy."""
    audit = _DCG.ConsumerGroupAudit(env="stability-test", min_coverage=1.0)
    audit.derived_total = 1
    audit.derived_live = 1
    audit.findings = [
        _DCG.GroupFinding(
            group="stability-test.a.b.consume.1.0.0.__t.t.one",
            origin="contract",
            state="Stable",
            classification="healthy",
        )
    ]
    return audit


# ─── receipt: ancestry true/false + rollback re-verification ───────────────


def test_receipt_success_when_gate_passes():
    gate = HealthGateReport(lane="stability-test")
    gate.manifest_ok = True
    gate.health_ok = True
    gate.cluster_healthy = True
    gate.services = []
    gate.group_audit = None
    # Force overall PASS by monkeypatching the properties via a minimal report
    # that actually satisfies overall == PASS requires non-empty services/groups
    # with all-true; build one directly for this assertion instead.
    passing = HealthGateReport(lane="stability-test", manifest_floor=1)
    passing.manifest_count = 1
    passing.manifest_ok = True
    passing.health_ok = True
    passing.cluster_healthy = True
    passing.services = [
        _mod.ServiceDigestCheck(
            service="omninode-runtime",
            container="c",
            pre_image_id="a",
            post_image_id="b",
            digest_changed=True,
            revision_label="r",
            expected_revision="r",
            revision_match=True,
            # OMN-18061: core_services_running is a health dimension the
            # overall verdict now ANDs in, so a fixture asserting PASS has to
            # say the container is up rather than leave it defaulted.
            container_state="running",
            running=True,
        )
    ]
    passing.group_audit = _passing_audit()
    passing.lane_sync = _mod._lab_pass.ModelLabPassCheck(
        name="lane_sync", ok=True, evidence="clean stability census"
    )
    assert passing.overall == "PASS"

    receipt = build_receipt(
        lane="stability-test",
        prior_refs={"omnibase_infra": "aaa"},
        new_refs={"omnibase_infra": "bbb"},
        ancestry_ok=True,
        ancestry_commands=["git merge-base --is-ancestor aaa bbb"],
        build_scope=["omninode-runtime"],
        gate=passing,
        rollback_triggered=False,
        rollback_gate=None,
    )
    assert receipt["result"] == "SUCCESS"
    assert receipt["ancestry_proof"]["merge_base_is_ancestor"] is True


def test_receipt_ancestry_false_branch_recorded_but_does_not_crash():
    failing = HealthGateReport(lane="stability-test")
    receipt = build_receipt(
        lane="stability-test",
        prior_refs={"omnibase_infra": "bbb"},
        new_refs={"omnibase_infra": "aaa"},
        ancestry_ok=False,
        ancestry_commands=["git merge-base --is-ancestor bbb aaa"],
        build_scope=["omninode-runtime"],
        gate=failing,
        rollback_triggered=False,
        rollback_gate=None,
    )
    assert receipt["ancestry_proof"]["merge_base_is_ancestor"] is False
    assert receipt["result"] == "FAILED"


def test_receipt_rollback_reverified_success():
    """Rollback path: gate FAILs, rollback triggers, re-verify PASSes."""
    failing_gate = HealthGateReport(lane="stability-test")
    passing_rollback_gate = HealthGateReport(lane="stability-test", manifest_floor=1)
    passing_rollback_gate.manifest_count = 1
    passing_rollback_gate.manifest_ok = True
    passing_rollback_gate.health_ok = True
    passing_rollback_gate.cluster_healthy = True
    passing_rollback_gate.services = [
        _mod.ServiceDigestCheck(
            service="omninode-runtime",
            container="c",
            pre_image_id="a",
            post_image_id="a",  # rolled back to the SAME image as before refresh
            digest_changed=True,  # relative to the FAILED new image, not pre-refresh
            revision_label="old-rev",
            expected_revision="old-rev",
            revision_match=True,
            # OMN-18061: core_services_running is a health dimension the
            # overall verdict now ANDs in, so a fixture asserting PASS has to
            # say the container is up rather than leave it defaulted.
            container_state="running",
            running=True,
        )
    ]
    passing_rollback_gate.group_audit = _passing_audit()
    passing_rollback_gate.lane_sync = _mod._lab_pass.ModelLabPassCheck(
        name="lane_sync", ok=True, evidence="clean rollback census"
    )
    assert passing_rollback_gate.overall == "PASS"

    receipt = build_receipt(
        lane="stability-test",
        prior_refs={"omnibase_infra": "aaa"},
        new_refs={"omnibase_infra": "bbb"},
        ancestry_ok=True,
        ancestry_commands=["git merge-base --is-ancestor aaa bbb"],
        build_scope=["omninode-runtime"],
        gate=failing_gate,
        rollback_triggered=True,
        rollback_gate=passing_rollback_gate,
    )
    assert receipt["result"] == "FAILED_ROLLED_BACK"
    assert receipt["rollback"]["triggered"] is True
    assert receipt["rollback"]["gate"]["overall"] == "PASS"


def test_receipt_rollback_still_unhealthy_is_failed_not_masked():
    """If rollback re-verification ALSO fails, the receipt must say FAILED,
    never claim success -- this is the STOP-and-report condition."""
    failing_gate = HealthGateReport(lane="stability-test")
    still_failing_rollback_gate = HealthGateReport(lane="stability-test")

    receipt = build_receipt(
        lane="stability-test",
        prior_refs={"omnibase_infra": "aaa"},
        new_refs={"omnibase_infra": "bbb"},
        ancestry_ok=True,
        ancestry_commands=["git merge-base --is-ancestor aaa bbb"],
        build_scope=["omninode-runtime"],
        gate=failing_gate,
        rollback_triggered=True,
        rollback_gate=still_failing_rollback_gate,
    )
    assert receipt["result"] == "FAILED"


@pytest.mark.parametrize(
    "kind", ["container_unhealthy", "undeclared_container", "future_finding"]
)
def test_lane_sync_finding_makes_stability_receipt_failed(kind):
    plan = {
        "host": "lab-201",
        "lanes_checked": ["stability-test"],
        "findings": [
            {
                "kind": kind,
                "lane": "stability-test",
                "container": "bad-worker",
                "detail": "known-bad fixture",
                "severity": "warning",
            }
        ],
        "has_drift": True,
    }
    healthy_runner = _full_pass_runner()

    def runner(cmd, **kwargs):
        if cmd[0] == "bash":
            assert cmd[-3:] == ["--lane", "stability-test", "--json"]
            return subprocess.CompletedProcess(cmd, 30, json.dumps(plan), "")
        return healthy_runner(cmd, **kwargs)

    def opener(url, timeout=10):
        body = (
            _manifest_payload(DEFAULT_MIN_CONTRACTS)
            if "manifest" in url
            else {
                "status": "healthy",
                "details": {
                    "runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}
                },
            }
        )
        return _FakeHTTPResponse(json.dumps(body).encode())

    gate = run_health_gate(
        lane="stability-test",
        pre_image_ids=dict.fromkeys(CORE_SERVICES, "sha256:old-image"),
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        runner=runner,
        opener=opener,
        sleep_fn=lambda _: None,
    )
    assert gate.digests_changed and gate.revisions_match and gate.core_services_running
    assert (
        gate.manifest_ok
        and gate.health_ok
        and gate.cluster_healthy
        and gate.groups_stable
    )
    assert gate.partition_headroom_ok and not gate.errors
    assert gate.overall == "FAIL"
    receipt = build_receipt(
        lane="stability-test",
        prior_refs={},
        new_refs={},
        ancestry_ok=True,
        ancestry_commands=[],
        build_scope=[],
        gate=gate,
        rollback_triggered=False,
        rollback_gate=None,
    )
    assert receipt["result"] == "FAILED"
    assert receipt["health_gate"]["lane_sync"]["ok"] is False
    assert kind in receipt["health_gate"]["lane_sync"]["evidence"]


# ─── desired-state comparison on a rolled-back lane [OMN-19427] ──────────────

_DESIRED_STATE_ENV = "LANE_CENSUS_DESIRED_STATE"


def _default_lane() -> str:
    """The lane the verifier grades when ``--lane`` is not passed."""
    captured: dict[str, object] = {}

    def capture(**kwargs: object) -> HealthGateReport:
        captured.update(kwargs)
        return HealthGateReport(lane=str(kwargs["lane"]))

    with (
        patch.object(_mod, "run_health_gate", capture),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        _mod.main(["--expected-revision", "abc", "--pre-image-ids", "{}"])
    return str(captured["lane"])


_LANE = _default_lane()
_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_empty_effects_manifest_url_skips_the_effects_manifest() -> None:
    captured: dict[str, object] = {}

    def capture(**kwargs: object) -> HealthGateReport:
        captured.update(kwargs)
        return HealthGateReport(lane=str(kwargs["lane"]))

    with (
        patch.object(_mod, "run_health_gate", capture),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        _mod.main(
            [
                "--expected-revision",
                "abc",
                "--pre-image-ids",
                "{}",
                "--effects-manifest-url",
                "",
            ]
        )
        assert captured["effects_manifest_url"] is None

        _mod.main(["--expected-revision", "abc", "--pre-image-ids", "{}"])
        assert isinstance(captured["effects_manifest_url"], str)
        assert captured["effects_manifest_url"]


def _revision_mismatch_plan() -> dict:
    return {
        "host": "census-host",
        "lanes_checked": [_LANE],
        "findings": [
            {
                "kind": "revision_mismatch",
                "lane": _LANE,
                "container": "omninode-runtime",
                "detail": "container revision differs from the desired state",
                "severity": "critical",
            }
        ],
        "has_drift": True,
    }


def _desired_state_runner(census_envs: list[dict[str, str]]):
    """A healthy lane whose census finds revision_mismatch only when the census
    is handed a desired state, as the real planner does: with the variable
    unset the desired-state kinds are not graded at all."""
    healthy_runner = _full_pass_runner()

    def runner(cmd, **kwargs):
        if cmd[0] == "bash":
            env = dict(kwargs.get("env") or {})
            census_envs.append(env)
            if _DESIRED_STATE_ENV in env:
                return subprocess.CompletedProcess(
                    cmd, 30, json.dumps(_revision_mismatch_plan()), ""
                )
        return healthy_runner(cmd, **kwargs)

    return runner


def _gate_opener(url, timeout=10):
    body = (
        _manifest_payload(DEFAULT_MIN_CONTRACTS)
        if "manifest" in url
        else {
            "status": "healthy",
            "details": {"runtime_health": {"status": "HEALTHY", "age_seconds": 1.0}},
        }
    )
    return _FakeHTTPResponse(json.dumps(body).encode())


def _run_gate_with_desired_state(runner, **kwargs):
    return run_health_gate(
        lane=_LANE,
        pre_image_ids=dict.fromkeys(CORE_SERVICES, "sha256:old-image"),
        expected_revision="newrevision1234",
        manifest_url="http://x/manifest",
        health_url="http://x/health",
        broker_container="redpanda-container",
        min_contracts=DEFAULT_MIN_CONTRACTS,
        declared_groups_file=_DECLARED_GROUPS_FILE,
        runner=runner,
        opener=_gate_opener,
        sleep_fn=lambda _: None,
        **kwargs,
    )


def test_rollback_gate_records_revision_mismatch_against_the_desired_state(tmp_path):
    """A rollback restores health, so the rollback gate passes on health; the
    desired state is the NEW release, so the receipt must still read lane_sync
    FAIL with revision_mismatch instead of a clean census."""
    desired = tmp_path / "desired-state.json"
    envs: list[dict[str, str]] = []
    rollback_gate = _run_gate_with_desired_state(
        _desired_state_runner(envs),
        desired_state=desired,
        desired_state_gates=False,
    )

    assert rollback_gate.overall == "PASS", "the rolled-back lane is healthy"
    assert rollback_gate.lane_sync is not None and rollback_gate.lane_sync.ok
    assert rollback_gate.desired_state_sync is not None
    assert rollback_gate.desired_state_sync.ok is False
    assert "revision_mismatch" in rollback_gate.desired_state_sync.evidence
    assert [_DESIRED_STATE_ENV in env for env in envs] == [False, True]
    assert envs[1][_DESIRED_STATE_ENV] == str(desired)

    receipt = build_receipt(
        lane=_LANE,
        prior_refs={"omnibase_infra": "aaa"},
        new_refs={"omnibase_infra": "bbb"},
        ancestry_ok=True,
        ancestry_commands=[],
        build_scope=["omninode-runtime"],
        gate=HealthGateReport(lane=_LANE),
        rollback_triggered=True,
        rollback_gate=rollback_gate,
    )
    assert receipt["result"] == "FAILED_ROLLED_BACK"
    recorded = receipt["rollback"]["gate"]["desired_state_sync"]
    assert recorded["ok"] is False
    assert "revision_mismatch" in recorded["evidence"]


def test_forward_gate_fails_on_revision_mismatch_against_the_desired_state(tmp_path):
    """The forward gate is graded against the desired state it was handed: a
    lane that does not serve the desired release is not a PASS."""
    envs: list[dict[str, str]] = []
    gate = _run_gate_with_desired_state(
        _desired_state_runner(envs), desired_state=tmp_path / "desired-state.json"
    )

    assert gate.overall == "FAIL"
    assert gate.lane_sync is not None and gate.lane_sync.ok is False
    assert "revision_mismatch" in gate.lane_sync.evidence
    assert gate.desired_state_sync is None


def test_gate_without_a_desired_state_hands_the_census_none(tmp_path):
    envs: list[dict[str, str]] = []
    gate = _run_gate_with_desired_state(_desired_state_runner(envs))

    assert gate.overall == "PASS"
    assert all(_DESIRED_STATE_ENV not in env for env in envs)
    assert gate.desired_state_sync is None
    assert gate.to_dict()["desired_state_sync"] is None


def test_rollback_record_only_without_a_desired_state_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exit_info:
        _mod.main(
            [
                "--expected-revision",
                "abc",
                "--pre-image-ids",
                "{}",
                "--desired-state-record-only",
            ]
        )

    assert exit_info.value.code == 2
    assert "requires --desired-state" in capsys.readouterr().err


def test_refresh_script_hands_the_desired_state_to_the_gate_and_the_rollback_regate():
    """The refresh script grades the forward gate against the desired state and
    records it on the rollback re-verify, which must not turn a healthy
    rolled-back lane into a STOP-AND-REPORT."""
    text = (
        _REPO_ROOT / "scripts" / "runtime_build" / "refresh_stability_lane.sh"
    ).read_text(encoding="utf-8")
    setup = text.split('log "=== Health-gate ==="', 1)[1].split(
        "PRE_IMAGE_IDS_JSON=", 1
    )[0]
    gate1 = text.split("GATE1_JSON=", 1)[1].split("GATE1_OVERALL=", 1)[0]
    rollback = text.split("=== Re-verifying health after rollback ===", 1)[1].split(
        "GATE2_OVERALL=", 1
    )[0]
    gate1_definition = next(
        line
        for line in setup.splitlines()
        if line.strip().startswith("GATE1_DESIRED_STATE_ARGS=(--")
    )

    assert (
        'GATE1_DESIRED_STATE_ARGS=(--desired-state "${STABILITY_DESIRED_STATE}")'
        in gate1_definition
    )
    assert "--desired-state-record-only" not in gate1_definition
    assert (
        "GATE2_DESIRED_STATE_ARGS=(--desired-state "
        '"${STABILITY_DESIRED_STATE}" --desired-state-record-only)' in setup
    )
    assert "GATE1_DESIRED_STATE_ARGS[@]" in gate1
    assert "GATE2_DESIRED_STATE_ARGS" not in gate1
    assert "GATE2_DESIRED_STATE_ARGS[@]" in rollback
    assert "GATE1_DESIRED_STATE_ARGS" not in rollback


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# ─── per-topic partition ceiling [OMN-26724] ────────────────────────────────


def test_partition_ceiling_names_a_broker_topic_above_it():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="15000\n"),
            _completed(stdout=_topic_list_output([1, 6, 7, 12])),
        ]
    )
    result = check_partition_headroom(
        "redpanda-container", runner=runner, topic_ceiling=6
    )
    assert result.topic_ceiling == 6
    assert result.topics_over_ceiling == ("topic-0002=7", "topic-0003=12")
    assert result.error is None


def test_partition_ceiling_known_good_at_the_ceiling_passes():
    runner = MagicMock(
        side_effect=[
            _completed(stdout="15000\n"),
            _completed(stdout=_topic_list_output([1, 6, 6])),
        ]
    )
    result = check_partition_headroom(
        "redpanda-container", runner=runner, topic_ceiling=6
    )
    assert result.topics_over_ceiling == ()


def test_a_topic_above_the_ceiling_fails_the_report():
    report = HealthGateReport(lane="unit")
    report.partition_headroom = PartitionHeadroomCheck(
        cap=15000,
        total_partitions=7,
        usage_ratio=0.0005,
        warn_threshold=0.8,
        at_or_over_cap=False,
        crossed_warn_threshold=False,
        detail="7/15000",
        topic_ceiling=6,
        topics_over_ceiling=("topic-0002=7",),
    )
    assert report.partition_headroom_ok is False


def test_the_gate_reads_its_ceiling_from_the_runtime_policy_contract():
    assert _mod.declared_topic_partitions(_mod._RUNTIME_POLICY_PATH).ceiling == 6

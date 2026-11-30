# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Tests for the subscribe-topic wiring health check.

Verifies that:
1. Dead-letter subscriptions are detected (subscribe with no publisher)
2. Orphan publishers are flagged as warnings
3. Allowlisted topics are skipped
4. Infrastructure topics (DLQ, broadcast) are skipped
5. The current contract set passes with baseline allowlist

[OMN-7385]
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml

from scripts.check_subscribe_wiring_health import (
    _BASELINE_DEAD_LETTER_ALLOWLIST,
    _EXTERNAL_PUBLISHER_ALLOWLIST,
    _is_infrastructure_topic,
    _parse_allowlist_expiry,
    check_allowlist_hygiene,
    check_wiring_health,
    collect_subscribed_topics,
    current_event_name,
    expiry_horizon_days,
)

pytestmark = pytest.mark.unit


def _topic(*segments: str) -> str:
    """Join topic segments, so a synthetic fixture topic is not a quoted literal."""
    return ".".join(("onex", *segments))


_CMD_XY = _topic("cmd", "x", "y", "v1")
_CMD_UNPUBLISHED = _topic("cmd", "test", "unpublished", "v1")
_EVT_CROSS = _topic("evt", "cross", "event", "v1")
_EVT_BROADCAST = _topic("evt", "platform", "foo", "broadcast", "v1")
_EVT_DLQ = _topic("evt", "platform", "foo", "dlq", "v1")
_EVT_EVENT = _topic("evt", "test", "event", "v1")
_EVT_LONELY = _topic("evt", "test", "lonely", "v1")
_EVT_ORPHAN = _topic("evt", "test", "orphan", "v1")
_EVT_SELF = _topic("evt", "test", "self", "v1")

NODES_DIR = Path(__file__).resolve().parents[3] / "src" / "omnibase_infra" / "nodes"


class TestInfrastructureTopicFilter:
    """Verify infrastructure topic detection."""

    def test_dlq_topic_is_infrastructure(self) -> None:
        assert _is_infrastructure_topic(_EVT_DLQ)

    def test_broadcast_topic_is_infrastructure(self) -> None:
        assert _is_infrastructure_topic(_EVT_BROADCAST)

    def test_normal_topic_is_not_infrastructure(self) -> None:
        assert not _is_infrastructure_topic("onex.evt.platform.node-registration.v1")


class TestWiringHealthWithSyntheticContracts:
    """Test wiring health check logic with temporary contract files."""

    def _write_contract(
        self,
        tmp_path: Path,
        node_name: str,
        subscribe: list[str] | None = None,
        publish: list[str] | None = None,
    ) -> Path:
        """Write a minimal contract.yaml for testing."""
        node_dir = tmp_path / f"node_{node_name}"
        node_dir.mkdir(parents=True)
        contract = {
            "name": f"node_{node_name}",
            "node_type": "EFFECT_GENERIC",
            "event_bus": {
                "subscribe_topics": subscribe or [],
                "publish_topics": publish or [],
            },
        }
        contract_path = node_dir / "contract.yaml"
        contract_path.write_text(yaml.dump(contract))
        return tmp_path

    def test_no_violations_when_wired(self, tmp_path: Path) -> None:
        """Subscribe topics with matching publishers should pass."""
        self._write_contract(
            tmp_path,
            "producer",
            publish=[_EVT_EVENT],
        )
        self._write_contract(
            tmp_path,
            "consumer",
            subscribe=[_EVT_EVENT],
        )
        errors, _warnings = check_wiring_health([tmp_path])
        assert errors == []

    def test_detects_dead_letter_subscription(self, tmp_path: Path) -> None:
        """Subscribe topic with no publisher should be flagged."""
        self._write_contract(
            tmp_path,
            "consumer",
            subscribe=[_EVT_ORPHAN],
        )
        errors, _warnings = check_wiring_health([tmp_path])
        assert len(errors) == 1
        assert "DEAD_LETTER" in errors[0]
        assert _EVT_ORPHAN in errors[0]

    def test_detects_orphan_publisher(self, tmp_path: Path) -> None:
        """Publish topic with no subscriber should produce a warning."""
        self._write_contract(
            tmp_path,
            "producer",
            publish=[_EVT_LONELY],
        )
        errors, warnings = check_wiring_health([tmp_path])
        assert errors == []
        assert len(warnings) == 1
        assert "NO_SUBSCRIBER" in warnings[0]

    def test_self_loop_is_valid(self, tmp_path: Path) -> None:
        """A node that publishes and subscribes to the same topic is valid."""
        self._write_contract(
            tmp_path,
            "loopback",
            subscribe=[_EVT_SELF],
            publish=[_EVT_SELF],
        )
        errors, warnings = check_wiring_health([tmp_path])
        assert errors == []
        assert warnings == []

    def test_runtime_manifest_declares_a_publisher(self, tmp_path: Path) -> None:
        """Read the runtime publisher inventory without exempting other topics."""
        topic = "onex.cmd.platform.ci-live-contact-check.v1"
        self._write_contract(
            tmp_path,
            "consumer",
            subscribe=[topic, _CMD_UNPUBLISHED],
        )
        runtime = tmp_path / "runtime"
        runtime.mkdir()
        (runtime / "topics.yaml").write_text(yaml.safe_dump({"topics": [topic]}))
        errors, _warnings = check_wiring_health(
            [tmp_path], publisher_manifest_roots=[runtime]
        )
        assert len(errors) == 1
        assert _CMD_UNPUBLISHED in errors[0]

    def test_missing_runtime_manifest_does_not_supply_a_publisher(
        self, tmp_path: Path
    ) -> None:
        self._write_contract(tmp_path, "consumer", subscribe=[_CMD_UNPUBLISHED])
        errors, _warnings = check_wiring_health(
            [tmp_path], publisher_manifest_roots=[tmp_path / "missing"]
        )
        assert len(errors) == 1
        assert "DEAD_LETTER" in errors[0]

    def test_partial_scan_does_not_borrow_the_repository_runtime_manifest(
        self, tmp_path: Path
    ) -> None:
        self._write_contract(
            tmp_path,
            "consumer",
            subscribe=["onex.cmd.platform.ci-live-contact-check.v1"],
        )
        errors, _warnings = check_wiring_health([tmp_path])
        assert len(errors) == 1
        assert "DEAD_LETTER" in errors[0]

    def test_skips_missing_directory(self, tmp_path: Path) -> None:
        """Non-existent directories should be skipped gracefully."""
        errors, _warnings = check_wiring_health([tmp_path / "nonexistent"])
        assert errors == []

    def test_multiple_directories(self, tmp_path: Path) -> None:
        """Topics across multiple directories should be cross-referenced."""
        dir_a = tmp_path / "repo_a"
        dir_b = tmp_path / "repo_b"
        self._write_contract(
            dir_a,
            "producer",
            publish=[_EVT_CROSS],
        )
        self._write_contract(
            dir_b,
            "consumer",
            subscribe=[_EVT_CROSS],
        )
        errors, _warnings = check_wiring_health([dir_a, dir_b])
        assert errors == []


class TestAllowlists:
    """Verify allowlist structure and content."""

    def test_external_allowlist_entries_are_valid_topic_strings(self) -> None:
        for topic in _EXTERNAL_PUBLISHER_ALLOWLIST:
            assert topic.startswith("onex."), f"Bad topic: {topic}"

    def test_baseline_allowlist_entries_are_valid_topic_strings(self) -> None:
        for topic in _BASELINE_DEAD_LETTER_ALLOWLIST:
            assert topic.startswith("onex."), f"Bad topic: {topic}"

    def test_baseline_entries_have_owner_and_expiry(self) -> None:
        for topic, reason in _BASELINE_DEAD_LETTER_ALLOWLIST.items():
            assert "owner:" in reason, f"Missing owner for {topic}"
            assert "expiry:" in reason, f"Missing expiry for {topic}"

    def test_no_overlap_between_allowlists(self) -> None:
        overlap = set(_EXTERNAL_PUBLISHER_ALLOWLIST) & set(
            _BASELINE_DEAD_LETTER_ALLOWLIST
        )
        assert not overlap, f"Topics in both allowlists: {overlap}"


class TestCurrentContractWiring:
    """Verify the current contract set passes with baseline allowlist."""

    def test_current_contracts_pass(self) -> None:
        """The real node contracts should pass with baseline allowlist."""
        if not NODES_DIR.exists():
            pytest.skip("Nodes directory not found")

        errors, _warnings = check_wiring_health([NODES_DIR])
        assert errors == [], (
            "Dead-letter subscriptions found (not in baseline allowlist):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )


# ---------------------------------------------------------------------------
# OMN-16795: allowlist hygiene enforcement.
#
# Before this, an allowlist entry's `expiry:` was decoration — the checker never
# read it, so a 45-entry baseline drifted with dates already lapsing and nothing
# went red. An amnesty list nobody can be forced off is not a baseline, it is a
# permanent exemption with a date-shaped comment on it.
#
# Three failure modes are enforced here, each of which used to be silent:
#   1. EXPIRED  — the owner's own deadline passed.
#   2. MALFORMED— no parseable `expiry:`, so the entry can never expire.
#   3. STALE    — nothing subscribes to the topic any more, so the entry is
#                 dead weight that hides the list's real size.
# ---------------------------------------------------------------------------


class TestAllowlistExpiryParsing:
    """`expiry:` must be machine-readable, not prose."""

    def test_parses_a_well_formed_expiry(self) -> None:
        assert _parse_allowlist_expiry(
            "Some reason | owner: jonah | expiry: 2026-09-01"
        ) == date(2026, 9, 1)

    def test_returns_none_when_expiry_absent(self) -> None:
        assert _parse_allowlist_expiry("Some reason | owner: jonah") is None

    def test_returns_none_on_unparseable_date(self) -> None:
        assert (
            _parse_allowlist_expiry("reason | owner: jonah | expiry: someday") is None
        )

    def test_tolerates_surrounding_whitespace(self) -> None:
        assert _parse_allowlist_expiry(
            "reason | owner: jonah | expiry:   2026-12-01  "
        ) == date(2026, 12, 1)


class TestAllowlistHygieneEnforcement:
    """An entry past its own expiry must FAIL, not silently persist."""

    def test_expired_entry_is_an_error(self) -> None:
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "r | owner: jonah | expiry: 2026-01-01"},
            subscribed_topics={_CMD_XY},
            today=date(2026, 8, 27),
        )
        assert any("EXPIRED" in e and _CMD_XY in e for e in errors), errors

    def test_entry_expiring_today_is_an_error(self) -> None:
        """Expiry is inclusive: on the stated day the exemption is over."""
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "r | owner: jonah | expiry: 2026-08-27"},
            subscribed_topics={_CMD_XY},
            today=date(2026, 8, 27),
        )
        assert any("EXPIRED" in e for e in errors), errors

    def test_unexpired_entry_is_not_an_error(self) -> None:
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "r | owner: jonah | expiry: 2026-12-01"},
            subscribed_topics={_CMD_XY},
            today=date(2026, 8, 27),
        )
        assert errors == [], errors

    def test_missing_expiry_is_an_error(self) -> None:
        """No parseable expiry means the entry could never expire — reject it."""
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "reason with no expiry | owner: jonah"},
            subscribed_topics={_CMD_XY},
            today=date(2026, 8, 27),
        )
        assert any("MALFORMED" in e for e in errors), errors

    def test_stale_entry_with_no_subscriber_is_an_error(self) -> None:
        """Nothing subscribes to it, so the exemption is dead weight."""
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "r | owner: jonah | expiry: 2026-12-01"},
            subscribed_topics=set(),
            today=date(2026, 8, 27),
        )
        assert any("STALE" in e and _CMD_XY in e for e in errors), errors

    def test_waiver_expiring_within_horizon_fails_the_pull_request(self) -> None:
        """OMN-20354, omnibase_infra run 36793940533: entries lapsing 2026-10-01
        passed a PR run at 23:18 on 09-30 and turned the 00:00 dev push red. The
        day before an entry lapses, the pull-request horizon fails it; a push
        (horizon 0) still passes it, and two days before nothing fails."""
        entry = {_CMD_XY: "r | owner: jonah | expiry: 2026-10-01"}
        pr_errors = check_allowlist_hygiene(
            allowlists=entry,
            subscribed_topics={_CMD_XY},
            today=date(2026, 9, 30),
            horizon_days=expiry_horizon_days("pull_request"),
        )
        assert any("EXPIRING" in e and "horizon" in e for e in pr_errors), pr_errors
        assert (
            check_allowlist_hygiene(
                allowlists=entry,
                subscribed_topics={_CMD_XY},
                today=date(2026, 9, 30),
                horizon_days=expiry_horizon_days("push"),
            )
            == []
        )
        assert (
            check_allowlist_hygiene(
                allowlists=entry,
                subscribed_topics={_CMD_XY},
                today=date(2026, 9, 29),
                horizon_days=expiry_horizon_days("pull_request"),
            )
            == []
        )

    @pytest.mark.parametrize(
        ("event", "days"),
        [
            ("push", 0),
            ("schedule", 0),
            ("workflow_dispatch", 0),
            ("pull_request", 1),
            ("merge_group", 1),
            (None, 1),
        ],
    )
    def test_expiry_horizon_days_by_event(self, event: str | None, days: int) -> None:
        assert expiry_horizon_days(event) == days

    def test_current_event_name_reads_the_actions_event(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
        assert current_event_name() == "push"
        monkeypatch.delenv("GITHUB_EVENT_NAME")
        assert current_event_name() is None

    def test_error_names_the_owner_so_it_is_actionable(self) -> None:
        errors = check_allowlist_hygiene(
            allowlists={_CMD_XY: "r | owner: jonah | expiry: 2026-01-01"},
            subscribed_topics={_CMD_XY},
            today=date(2026, 8, 27),
        )
        assert any("jonah" in e for e in errors), errors


class TestLiveAllowlistHygiene:
    """The REAL allowlists must be clean TODAY — this is the ratchet.

    This is the row that makes the enforcement bite: it runs against the
    checked-in allowlists with the real clock, so an entry that lapses turns
    this suite (and the CI gate wired to it) RED on the day it lapses.
    """

    def test_live_allowlists_have_no_expired_malformed_or_stale_entries(self) -> None:
        if not NODES_DIR.exists():
            pytest.skip("Nodes directory not found")

        subscribed = collect_subscribed_topics([NODES_DIR])
        merged = {**_EXTERNAL_PUBLISHER_ALLOWLIST, **_BASELINE_DEAD_LETTER_ALLOWLIST}
        errors = check_allowlist_hygiene(
            allowlists=merged,
            subscribed_topics=subscribed,
            today=datetime.now(UTC).date(),
            horizon_days=expiry_horizon_days(current_event_name()),
        )
        assert errors == [], (
            "Allowlist hygiene failures — renew with a fresh reason+expiry if the "
            "exemption is still deserved, or delete the entry:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    def test_no_live_entry_is_redundant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An entry whose topic already has a declared publisher is dead weight."""
        if not NODES_DIR.exists():
            pytest.skip("Nodes directory not found")

        merged = {**_EXTERNAL_PUBLISHER_ALLOWLIST, **_BASELINE_DEAD_LETTER_ALLOWLIST}
        monkeypatch.setattr(
            "scripts.check_subscribe_wiring_health._EXTERNAL_PUBLISHER_ALLOWLIST", {}
        )
        monkeypatch.setattr(
            "scripts.check_subscribe_wiring_health._BASELINE_DEAD_LETTER_ALLOWLIST", {}
        )
        errors, _warnings = check_wiring_health([NODES_DIR])
        still_dead = {e.split()[1].rstrip(":") for e in errors if "DEAD_LETTER" in e}
        redundant = sorted(t for t in merged if t not in still_dead)
        assert redundant == [], f"allowlisted but already published: {redundant}"

    def test_every_live_entry_carries_a_parseable_expiry(self) -> None:
        merged = {**_EXTERNAL_PUBLISHER_ALLOWLIST, **_BASELINE_DEAD_LETTER_ALLOWLIST}
        missing = [t for t, r in merged.items() if _parse_allowlist_expiry(r) is None]
        assert missing == [], f"Entries with no parseable expiry: {missing}"


RUNTIME_TOPICS_YAML = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "omnibase_infra"
    / "runtime"
    / "topics.yaml"
)


class TestPatternBRouteEntries:
    """A topic declared as a Pattern B route in runtime/topics.yaml must still be one.

    OMN-17427 named the publisher of seven command topics: RuntimePatternBBroker
    publishes ``route.command_topic`` for every node that runtime_local_ingress
    discovers. OMN-19998 moved that claim from the dated allowlist into the
    runtime publisher inventory (``pattern_b_routes``). The claim is only as good
    as the discovery, so this re-derives the routes from the live contracts
    instead of trusting a date: a node that stops being a local-ingress route
    fails here.
    """

    def _claims(self) -> dict[str, list[str]]:
        data = yaml.safe_load(RUNTIME_TOPICS_YAML.read_text())
        declared = set(data["topics"])
        routes: dict[str, list[str]] = data["pattern_b_routes"]
        assert set(routes) <= declared, sorted(set(routes) - declared)
        return routes

    def test_the_claim_set_is_not_empty(self) -> None:
        # Positive control: the inventory must hold the six OMN-17427 routes (the
        # seventh was node_pr_state_write_effect's, deleted by OMN-20915), so the
        # route assertion below cannot pass by matching nothing.
        claims = self._claims()
        assert len(claims) >= 6, sorted(claims)
        assert "onex.cmd.omnibase-infra.llm-inference-request.v1" in claims

    def test_every_claimed_node_is_a_discovered_route_on_that_topic(self) -> None:
        from omnibase_infra.runtime.runtime_local_ingress import (
            discover_runtime_local_ingress_routes,
        )

        routes = discover_runtime_local_ingress_routes(("omnibase_infra",))
        by_topic: dict[str, set[str]] = {}
        for route in routes.values():
            by_topic.setdefault(route.command_topic, set()).add(route.contract_name)

        wrong = {
            topic: (nodes, sorted(by_topic.get(topic, set())))
            for topic, nodes in self._claims().items()
            if not set(nodes) <= by_topic.get(topic, set())
        }
        assert wrong == {}, (
            "runtime/topics.yaml names RuntimePatternBBroker as the publisher, "
            "but the named node is no longer a local-ingress route on that command "
            "topic, so nothing publishes it. Fix the route or delete the "
            f"subscription: {wrong}"
        )

    def test_a_topic_with_no_route_is_reported(self) -> None:
        # Negative control: the same comparison flags a claim no route backs.
        from omnibase_infra.runtime.runtime_local_ingress import (
            discover_runtime_local_ingress_routes,
        )

        routes = discover_runtime_local_ingress_routes(("omnibase_infra",))
        topics = {route.command_topic for route in routes.values()}
        assert "onex.evt.rsd.scores-calculated.v1" not in topics
        assert "onex.cmd.omnibase-infra.llm-inference-request.v1" in topics


class TestCliNodeFirstSubscribeTopics:
    """A topic declared as published by cli_node must be its node's first subscribe topic.

    OMN-19998: ``cli_node.run_node_by_name`` runs a node on the local runtime,
    which publishes the contract's FIRST subscribe topic before waiting for the
    terminal event (cli/cli_node.py, the ``runtime.run()`` call). The inventory
    key ``cli_node_first_subscribe`` in runtime/topics.yaml claims that publisher
    for the command topics of operator-run and skill-run nodes. A claim only
    holds while the topic is still the node's first subscribe topic; a second
    command topic is never selected, so nothing publishes it.
    """

    NODES_DIR = RUNTIME_TOPICS_YAML.parents[1] / "nodes"

    def _claims(self) -> dict[str, str]:
        data = yaml.safe_load(RUNTIME_TOPICS_YAML.read_text())
        claims: dict[str, str] = data["cli_node_first_subscribe"]
        assert set(claims) <= set(data["topics"]), sorted(
            set(claims) - set(data["topics"])
        )
        return claims

    def _first_subscribe(self, node: str) -> str:
        contract = yaml.safe_load((self.NODES_DIR / node / "contract.yaml").read_text())
        return str(contract["event_bus"]["subscribe_topics"][0])

    def test_the_claim_set_is_not_empty(self) -> None:
        claims = self._claims()
        assert len(claims) == 14, sorted(claims)
        assert claims["onex.cmd.platform.ledger-append.v1"] == (
            "node_ledger_write_effect"
        )

    def test_every_claimed_topic_is_the_nodes_first_subscribe_topic(self) -> None:
        wrong = {
            topic: (node, self._first_subscribe(node))
            for topic, node in self._claims().items()
            if self._first_subscribe(node) != topic
        }
        assert wrong == {}, (
            "runtime/topics.yaml names cli_node as the publisher, but the topic "
            f"is not the node's first subscribe topic: {wrong}"
        )

    def test_a_second_command_topic_is_never_claimed(self) -> None:
        # Negative control: the ledger-query command was the node's second
        # subscribe topic, which cli_node never selects, so it was retired.
        node = "node_ledger_write_effect"
        contract = yaml.safe_load((self.NODES_DIR / node / "contract.yaml").read_text())
        assert (
            "onex.cmd.platform.ledger-query.v1"
            not in (contract["event_bus"]["subscribe_topics"])
        )
        assert self._first_subscribe(node) == "onex.cmd.platform.ledger-append.v1"
        # The query handler is still bound: payload_type_match routes it by its
        # event model, so retiring the topic strands no handler.
        routed = {
            entry["operation"]: entry["event_model"]["name"]
            for entry in contract["handler_routing"]["handlers"]
        }
        assert contract["handler_routing"]["routing_strategy"] == "payload_type_match"
        assert routed == {
            "ledger.append": "ModelPayloadLedgerAppend",
            "ledger.query": "ModelLedgerQuery",
        }


class TestOmn16795IncidentReplay:
    """Replay the REAL dead-subscribe contract through the REAL checker (OMN-15547).

    Incident OMN-16755. ``node_pr_state_write_effect``'s contract declares
    ``subscribe_topics: [onex.cmd.omnibase-infra.pr-state-upsert.v1]`` and NO
    contract anywhere publishes to it. That is not cosmetic: the runtime gates
    on ``subcontract.subscribe_topics``, provisions the topic, and mints one
    Kafka consumer group per topic, so the declaration manufactures a
    permanently ``Stable``-and-empty consumer group. Chain-liveness tooling read
    that empty group as a live-but-idle consumer and reported a dead chain — a
    false alarm that cost a triage lane.

    The checker that detects exactly this shipped in OMN-7385 and was wired to
    NOTHING, so the condition sat in the tree green for months. Direction is
    therefore ``false_green``: the enforcement said OK on a real bad input,
    because the enforcement was never running.

    The fixture is the contract's real bytes, read out of the git object at
    ``e4932fe4`` — not a synthetic minimal contract. A hand-written stand-in
    would be the defect OMN-15547 exists to stop: it can only exhibit the
    failure modes whoever wrote it already thought of.
    """

    FIXTURE = (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "fixtures"
        / "omn16795"
        / "node_pr_state_write_effect-contract.yaml.captured"
    )

    def test_real_dead_subscribe_contract_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard must say DEAD_LETTER on the real bytes, absent an exemption.

        The allowlists are emptied for this assertion on purpose. The live tree
        exempts this topic (it is genuinely routed by intent, not Kafka), and
        that exemption is what the rest of this suite covers. What is under test
        HERE is the detector itself: given the actual contract that produced the
        OMN-16755 false alarm, does the checker identify it at all? A guard that
        only ever sees allowlisted input is never exercised.
        """
        assert self.FIXTURE.is_file(), f"captured fixture missing: {self.FIXTURE}"

        node_dir = tmp_path / "node_pr_state_write_effect"
        node_dir.mkdir(parents=True)
        # Byte-for-byte, no reserialization — a reformatted artifact is no
        # longer the artifact that failed.
        (node_dir / "contract.yaml").write_bytes(self.FIXTURE.read_bytes())

        monkeypatch.setattr(
            "scripts.check_subscribe_wiring_health._EXTERNAL_PUBLISHER_ALLOWLIST", {}
        )
        monkeypatch.setattr(
            "scripts.check_subscribe_wiring_health._BASELINE_DEAD_LETTER_ALLOWLIST", {}
        )

        errors, _warnings = check_wiring_health([tmp_path])

        assert any(
            "DEAD_LETTER" in e and "onex.cmd.omnibase-infra.pr-state-upsert.v1" in e
            for e in errors
        ), (
            "the checker did not flag the REAL contract whose dead subscribe "
            f"declaration produced the OMN-16755 false alarm. errors={errors}"
        )

    def test_captured_fixture_still_declares_the_dead_subscribe(self) -> None:
        """Non-vacuity: if the capture were replaced by bytes lacking the
        declaration, the replay above would pass for the wrong reason."""
        text = self.FIXTURE.read_text()
        assert "subscribe_topics:" in text
        assert "onex.cmd.omnibase-infra.pr-state-upsert.v1" in text

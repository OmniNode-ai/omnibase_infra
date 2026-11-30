#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Subscribe-topic wiring health check.

Static analysis that verifies every contract-declared subscribe_topic has
at least one matching publisher in a contract or runtime topics manifest. Detects "dead
letter" subscriptions where a node declares it consumes from a topic but
no node in the system publishes to it.

Also checks the reverse: every publish_topic should have at least one
subscriber (warning only, not blocking).

This catches the exact class of bug where:
- A contract.yaml declares subscribe_topics
- But no consumer runtime wiring exists (no publisher feeds the topic)
- Messages are silently lost or the subscription is purely aspirational

Uses the existing ContractTopicExtractor for YAML parsing.

Usage::

    uv run python scripts/check_subscribe_wiring_health.py
    uv run python scripts/check_subscribe_wiring_health.py --verbose
    uv run python scripts/check_subscribe_wiring_health.py --contracts-dir src/omnibase_infra/nodes
    uv run python scripts/check_subscribe_wiring_health.py --extra-contracts-dir ../omniclaude/src/omniclaude/nodes

Exit codes:
    0 = all subscribe topics have at least one publisher (or are allowlisted)
    1 = one or more dead-letter subscribe topics found

[OMN-7385]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

# Allow running as a standalone script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from omnibase_infra.tools.contract_topic_extractor import (
    ContractTopicExtractor as CanonicalContractTopicExtractor,
)
from omnibase_infra.topics.contract_topic_extractor import ContractTopicExtractor

# ---------------------------------------------------------------------------
# Allowlist: subscribe topics that are intentionally consumed from external
# sources (webhooks, CLI triggers, cross-repo publishers not in this scan).
# Format: "topic": "reason | owner | expiry"
# ---------------------------------------------------------------------------

_EXTERNAL_PUBLISHER_ALLOWLIST: dict[str, str] = {
    # OMN-19998 (2026-11-30): the entries dated 2026-12-01 whose publisher could
    # be read from source moved to the runtime publisher inventory
    # (src/omnibase_infra/runtime/topics.yaml), where each names its publisher;
    # three more were redundant (the topic already has a declared publisher).
    # What remains here is a publisher this repository cannot read, or none found.
    #
    # Savings correlation batch compute: triggered directly by an in-process
    # asyncio loop in service_kernel.py (HandlerSavingsCorrelation.
    # run_correlation_batch), never published to over Kafka at all. Declared
    # purely so operation_match auto-wiring resolves a real handler for the
    # node's savings.correlation_batch_compute capability. (OMN-16293)
    "onex.cmd.omnibase-infra.savings-correlation-batch-compute.v1": "Triggered directly by an in-process periodic asyncio loop in service_kernel.py (HandlerSavingsCorrelation), never published over Kafka | owner: jonah | expiry: 2026-12-01",
    # Runner-fleet-maintain tick: the stated trigger (the OMN-13915
    # runner-fleet-canary schedule, OMN-13942) does not reference this topic;
    # .github/workflows/runner-fleet-canary.yml runs scripts/ci/runner_fleet_canary.sh only.
    "onex.cmd.omnibase-infra.runner-fleet-maintain-start.v1": "Triggered by the reused OMN-13915 runner-fleet-canary GHA schedule, not Kafka | owner: jonah | expiry: 2026-12-01",
    # OMN-15006: node_ledger_projection_compute widened subscribe_topics to
    # OCC governance + omnimarket-redeploy topics whose canonical publisher
    # contracts live in onex_change_control / omnimarket. The onex_change_control
    # checkout read on 2026-11-30 (2026-10-02) defines both topics and their wire
    # schemas but holds no publish site for either.
    "onex.evt.occ.nightly-promotion.v1": "Published by onex_change_control nightly dev-to-main promotion pipeline (GovernanceTopic.NIGHTLY_PROMOTION), cross-repo | owner: jonah | expiry: 2026-12-01",
    "onex.evt.omnimarket.runtime-deployment-proof.v1": "Published by omnimarket node_redeploy per-lane probe (GovernanceTopic.RUNTIME_DEPLOYMENT_PROOF, OMN-12576), cross-repo | owner: jonah | expiry: 2026-12-01",
    # OMN-15168 (epic OMN-15154): the forwarded terminal-match topic of the
    # private steel_onslaught repo (STEEL_MATCH_TERMINAL_TOPIC, OMN-15167). No
    # steel_onslaught checkout with commits exists on the host that read it.
    "onex.evt.steel-onslaught.match-terminal.v1": "Published by steel_onslaught's KafkaTerminalEventForwarder (STEEL_MATCH_TERMINAL_TOPIC, OMN-15167), cross-repo (private personal repo) | owner: jonah | expiry: 2026-12-01",
    # OMN-16265: node_fault_inject_fixture_compute's command topic is
    # deliberately published only by an external fault-injection caller
    # (a manual run per knowledge-base:runbooks/fault-inject-fixture-dlq-offset-withholding.md).
    # No script, workflow or sibling repository publishes it.
    "onex.cmd.omnibase-infra.fault-inject-fixture.v1": "Published by an external fault-injection caller (manual run or future regression script per the fixture's runbook), not a contract-declared node | owner: jonah | expiry: 2026-12-01",
}

# ---------------------------------------------------------------------------
# Baseline allowlist: pre-existing dead-letter subscriptions (OMN-7385).
# These topics have subscribe_topics declared in contracts but no matching
# publish_topics in any contract. Each entry represents a known gap.
# New entries are tech debt. Removing entries (by adding publisher contracts)
# is the goal.
#
# Format: "topic": "reason | owner | expiry"
# Current baseline: 2026-04-10 (45 entries)
# Target: 0 entries
# ---------------------------------------------------------------------------
# fmt: off
_BASELINE_DEAD_LETTER_ALLOWLIST: dict[str, str] = {
    # OMN-18013 removed THREE entries here (contract-resolve-requested,
    # router.routing-outcome, rsd.scores-stored). Each exempted a topic whose only
    # subscriber was a declaration no handler_routing entry could ever be assigned,
    # and all three carried the OMN-16795 short leash "prove the publisher or
    # delete the subscribe declaration". The subscribe declarations are deleted in
    # the same commit, so the exemptions became dead weight and this file's own
    # rule applies ("STALE ... delete the entry").
    #
    # THREE further entries were removed and then RESTORED in the same change,
    # which is worth recording so the next reader does not re-delete them. Their
    # subscriptions look identical to the three above — declared, with no
    # handler_routing — but they are NOT dead: the runtime never auto-subscribed
    # them (a contract with no handler_routing is SKIPPED before the subscribe
    # decision), and each topic has a real consumer outside auto-wiring: the
    # kernel's ContractRegistrationEventRouter for the two contract-lifecycle
    # topics, ContextAuditConsumer for the context-audit DLQ topic. Deleting them
    # de-provisioned live topics and dropped generated enum members that
    # models/projection/projection_contract_registry.py imports. "No dispatcher"
    # and "no consumer" are different claims; only the second justifies deletion.
    #
    # OMN-17427 (2026-10-01) cleared the 22 entries whose OMN-16795 short leash
    # ("prove the publisher or delete the subscribe declaration") lapsed that day.
    # FIFTEEN event topics had no publisher anywhere in the fleet (every omni_home
    # clone grepped): their subscribe declarations, and the handler_routing
    # entries that owned them, are deleted from the merge-sweep workflow orchestrator (since removed),
    # node_scope_workflow_orchestrator, node_rsd_orchestrator,
    # node_routing_orchestrator, node_chain_orchestrator, node_chain_store_effect and
    # node_event_forward_effect, and the entries go with them. SEVEN command topics
    # DO have a publisher, so they moved to _EXTERNAL_PUBLISHER_ALLOWLIST with the
    # publisher named: RuntimePatternBBroker, through the node's discovered
    # local-ingress route (and, for remote-agent-invoke, omnimarket too).
    # OMN-19998 (2026-11-30): the entries dated 2026-12-01 whose publisher was
    # read from source moved to src/omnibase_infra/runtime/topics.yaml. These
    # remain because the stated publisher is false or absent, and each topic is
    # the only trigger of a node, so the fix is a decision about that node.
    "onex.cmd.omnibase-infra.coding-agent-invoke.v1": "Published by coding-agent workflow clients as the external entrypoint | owner: jonah | expiry: 2026-12-01",
    "onex.cmd.omnibase-infra.build-loop-append.v1": "Routed via intent from node_build_loop_projection_compute, not Kafka publish | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: stated in-repo publisher confirmed by non-enum source reference]",
    "onex.cmd.omnibase-infra.gateway-link-health-upsert.v1": "Routed via intent from node_gateway_link_health_projection_compute, not Kafka publish (OMN-15570) | owner: jonah | expiry: 2026-12-01",
    "onex.cmd.omnibase-infra.validation-ledger-append.v1": "Routed via intent from node_validation_ledger_projection_compute, not Kafka publish | owner: jonah | expiry: 2026-12-01",
    "onex.cmd.omnibase-infra.topic-migration-execute.v1": "Migration command issued by operator/runtime (node_topic_migration_executor_effect), not Kafka publisher | owner: jonah | expiry: 2026-12-01",
    "onex.cmd.platform.ledger-append.v1": "Internal runtime ledger operation | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: stated in-repo publisher confirmed by non-enum source reference]",
    "onex.cmd.platform.ledger-query.v1": "Internal runtime ledger query | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: stated in-repo publisher confirmed by non-enum source reference]",
    "onex.cmd.router.route-request.v1": "Route request from omniclaude hooks | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: publisher is outside omnibase_infra, so this claim is NOT falsifiable from this repo; exemption kept on that basis]",
    "onex.cmd." "rsd.score.v1": "RSD scoring triggered externally | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: publisher is outside omnibase_infra, so this claim is NOT falsifiable from this repo; exemption kept on that basis]",
    "onex.evt.omniclaude.context-audit-dlq.v1": "Published by omniclaude context audit | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: publisher is outside omnibase_infra, so this claim is NOT falsifiable from this repo; exemption kept on that basis] [OMN-18013 2026-09-07: subscribe declaration KEPT — ContextAuditConsumer consumes this topic outside auto-wiring and this contract is where TopicProvisioner owns it]",
    "onex.evt.platform.contract-deregistered.v1": "Published by contract management runtime | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: stated in-repo publisher confirmed by non-enum source reference] [OMN-18013 2026-09-07: subscribe declaration KEPT — service_kernel subscribes this topic to ContractRegistrationEventRouter with required_for_readiness=True]",
    "onex.evt.platform.merge-gate-decision.v1": "Published by CI merge gate integration | owner: jonah | expiry: 2026-12-01 [OMN-16795 re-verified 2026-08-27: publisher is outside omnibase_infra, so this claim is NOT falsifiable from this repo; exemption kept on that basis]",
    "onex.cmd.omnibase-infra.onboarding-start.v1": "Triggered by /onboarding skill via claude -p, not Kafka | owner: jonah | expiry: 2026-12-01",
}
# fmt: on

# DLQ and broadcast topics are infrastructure-scoped, skip them
_INFRASTRUCTURE_PREFIXES = (".dlq.", ".broadcast.")


def _is_infrastructure_topic(topic: str) -> bool:
    """Check if a topic is infrastructure-scoped (DLQ, broadcast)."""
    return any(prefix in topic for prefix in _INFRASTRUCTURE_PREFIXES)


# ---------------------------------------------------------------------------
# Allowlist hygiene (OMN-16795)
#
# Until now the ``expiry:`` in every allowlist reason was decoration: nothing
# read it. That is what let a 45-entry baseline accumulate with dates already
# lapsing — an exemption list nobody can be forced off is not a baseline, it is
# a permanent amnesty with a date-shaped comment attached.
#
# Three failure modes, all previously silent:
#   EXPIRED   the owner's own stated deadline has passed (inclusive: on the
#             stated day the exemption is over).
#   MALFORMED no parseable ``expiry:``, so the entry could never expire.
#   STALE     no contract subscribes to the topic any more, so the entry is
#             dead weight inflating the list and hiding its real size.
#
# STALE matters as much as EXPIRED: an allowlist that keeps entries for topics
# nobody consumes reports a debt number that is mostly fiction, and the fiction
# is what makes the real entries easy to ignore.
# ---------------------------------------------------------------------------

_EXPIRY_RE = re.compile(r"expiry:\s*(\d{4})-(\d{2})-(\d{2})")
_OWNER_RE = re.compile(r"owner:\s*([^|]+)")


def _parse_allowlist_expiry(reason: str) -> date | None:
    """Extract the ``expiry: YYYY-MM-DD`` date from an allowlist reason.

    Returns ``None`` when the field is absent or not a real calendar date —
    both of which the hygiene check treats as MALFORMED rather than as
    "no expiry, therefore fine".
    """
    match = _EXPIRY_RE.search(reason)
    if match is None:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _parse_allowlist_owner(reason: str) -> str:
    match = _OWNER_RE.search(reason)
    return match.group(1).strip() if match else "unowned"


def collect_subscribed_topics(contracts_dirs: list[Path]) -> set[str]:
    """Every non-infrastructure topic some contract in these dirs subscribes to."""
    extractor = ContractTopicExtractor()
    subscribed: set[str] = set()
    for contracts_dir in contracts_dirs:
        if not contracts_dir.exists():
            continue
        manifest = extractor.scan(contracts_dir)
        for node_topics in manifest.nodes.values():
            for topic in node_topics.subscribe_topics:
                if not _is_infrastructure_topic(topic):
                    subscribed.add(topic)
    return subscribed


# OMN-20354: the events whose run judges a tree already on its branch. Only
# there does an expiring exemption fail no earlier than its real expiry.
POST_MERGE_EVENTS: frozenset[str] = frozenset({"push", "schedule", "workflow_dispatch"})
EXPIRY_FAIL_HORIZON_DAYS = 1


def expiry_horizon_days(event_name: str | None) -> int:
    """Days before its expiry at which an exemption already fails (OMN-20354).

    A pull_request or merge_group run, and a local run with no event, fail an
    exemption the day before it lapses. On 2026-10-01 the PR that landed at
    00:00 (omnibase_infra#4372) had passed this gate at 23:18 the night before,
    and the 22 exemptions that lapsed at midnight turned dev red for 3.8h with
    no code change (run 36793940533). A push, schedule or dispatch run judges
    only the real expiry, so dev stays green while pull requests carry it.
    """
    return 0 if event_name in POST_MERGE_EVENTS else EXPIRY_FAIL_HORIZON_DAYS


def current_event_name() -> str | None:
    """The GitHub Actions event this process runs under; ``None`` locally."""
    return os.environ.get("GITHUB_EVENT_NAME") or None


def check_allowlist_hygiene(
    allowlists: dict[str, str],
    subscribed_topics: set[str],
    today: date,
    horizon_days: int = 0,
) -> list[str]:
    """Return one error per expired, malformed, or stale allowlist entry.

    Args:
        allowlists: merged ``topic -> "reason | owner: X | expiry: YYYY-MM-DD"``.
        subscribed_topics: topics some contract actually subscribes to.
        today: the clock, injected so the enforcement itself is testable.
        horizon_days: an entry lapsing within this many days also fails
            (OMN-20354, see :func:`expiry_horizon_days`).
    """
    errors: list[str] = []
    for topic, reason in sorted(allowlists.items()):
        owner = _parse_allowlist_owner(reason)
        expiry = _parse_allowlist_expiry(reason)

        if topic not in subscribed_topics:
            errors.append(
                f"STALE: {topic} is allowlisted but NO contract subscribes to it "
                f"(owner: {owner}). The exemption is dead weight — delete the entry."
            )
            continue

        if expiry is None:
            errors.append(
                f"MALFORMED: {topic} has no parseable 'expiry: YYYY-MM-DD' "
                f"(owner: {owner}). An entry that cannot expire is a permanent "
                f"amnesty; give it a real date."
            )
            continue

        if expiry <= today:
            errors.append(
                f"EXPIRED: {topic} exemption lapsed on {expiry.isoformat()} "
                f"(owner: {owner}). Either fix the gap (add a contract publisher) "
                f"or renew with a FRESH reason and expiry that says what changed."
            )
        elif expiry <= today + timedelta(days=horizon_days):
            errors.append(
                f"EXPIRING: {topic} exemption lapses on {expiry.isoformat()}, inside "
                f"the {horizon_days}-day pull-request horizon (OMN-20354) "
                f"(owner: {owner}). Fix the gap or renew it now, before the date "
                f"passes and dev goes red."
            )
    return errors


def check_wiring_health(
    contracts_dirs: list[Path],
    verbose: bool = False,
    *,
    publisher_manifest_roots: list[Path] | None = None,
) -> tuple[list[str], list[str]]:
    """Check subscribe/publish topic wiring across all contracts.

    Allowlist hygiene (OMN-16795) is deliberately NOT checked here — see
    :func:`check_allowlist_hygiene`, which ``main()`` runs against the real
    contract tree. Folding it in here would make every caller that scans a
    partial or synthetic directory report the entire allowlist as stale.

    Args:
        contracts_dirs: Directories to scan for contract.yaml files.
        verbose: Print detailed output.
        publisher_manifest_roots: Producer-owned topics.yaml inventories. Defaults
            to the runtime inventory only when scanning this repository's full
            node directory; partial scans must supply their own inventories.

    Returns:
        Tuple of (errors, warnings).
        errors: Dead-letter subscribe topics (no publisher exists).
        warnings: Orphan publish topics (no subscriber exists).
    """
    extractor = ContractTopicExtractor()

    # Collect all topics across all directories
    all_subscribe: dict[str, list[str]] = defaultdict(list)  # topic -> [node_names]
    all_publish: dict[str, list[str]] = defaultdict(list)  # topic -> [node_names]

    for contracts_dir in contracts_dirs:
        if not contracts_dir.exists():
            if verbose:
                print(f"SKIP: Directory not found: {contracts_dir}")
            continue

        manifest = extractor.scan(contracts_dir)

        for node_name, node_topics in manifest.nodes.items():
            for topic in node_topics.subscribe_topics:
                if not _is_infrastructure_topic(topic):
                    all_subscribe[topic].append(node_name)
            for topic in node_topics.publish_topics:
                if not _is_infrastructure_topic(topic):
                    all_publish[topic].append(node_name)

    # OMN-18648: RuntimeLocal publishes the initial command on behalf of the
    # generic node CLI. Read the same runtime publisher inventory as topic
    # codegen instead of inventing a node publisher or expanding an allowlist.
    if publisher_manifest_roots is None:
        nodes_dir = (_SRC_DIR / "omnibase_infra" / "nodes").resolve()
        publisher_manifest_roots = (
            [_SRC_DIR / "omnibase_infra" / "runtime"]
            if any(directory.resolve() == nodes_dir for directory in contracts_dirs)
            else []
        )
    publisher_extractor = CanonicalContractTopicExtractor()
    for root in publisher_manifest_roots:
        for entry in publisher_extractor.extract_from_skill_manifests(root):
            if not _is_infrastructure_topic(entry.topic):
                all_publish[entry.topic].append(f"{root.name}/topics.yaml")

    if verbose:
        print(f"Scanned: {sum(1 for d in contracts_dirs if d.exists())} directories")
        print(f"Subscribe topics: {len(all_subscribe)}")
        print(f"Publish topics: {len(all_publish)}")
        print()

    errors: list[str] = []
    warnings: list[str] = []

    # Check: every subscribe topic should have a publisher
    for topic, subscribers in sorted(all_subscribe.items()):
        if topic in _EXTERNAL_PUBLISHER_ALLOWLIST:
            if verbose:
                print(
                    f"  ALLOWLISTED (external): {topic} (subscribed by {', '.join(subscribers)})"
                )
            continue

        if topic in _BASELINE_DEAD_LETTER_ALLOWLIST:
            if verbose:
                print(
                    f"  ALLOWLISTED (baseline): {topic} (subscribed by {', '.join(subscribers)})"
                )
            continue

        if topic not in all_publish:
            errors.append(
                f"DEAD_LETTER: {topic} subscribed by [{', '.join(subscribers)}] "
                f"but no contract or runtime manifest publishes to it"
            )
        elif verbose:
            publishers = all_publish[topic]
            print(
                f"  OK: {topic} "
                f"(pub: {', '.join(publishers)} -> sub: {', '.join(subscribers)})"
            )

    # Check: every publish topic should have a subscriber (warning only)
    for topic, publishers in sorted(all_publish.items()):
        if _is_infrastructure_topic(topic):
            continue
        if topic not in all_subscribe and topic not in _EXTERNAL_PUBLISHER_ALLOWLIST:
            warnings.append(
                f"NO_SUBSCRIBER: {topic} published by [{', '.join(publishers)}] "
                f"but no contract subscribes to it"
            )

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check subscribe-topic wiring health across contracts"
    )
    parser.add_argument(
        "--contracts-dir",
        type=Path,
        default=_REPO_ROOT / "src" / "omnibase_infra" / "nodes",
        help="Primary contracts directory to scan",
    )
    parser.add_argument(
        "--extra-contracts-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional contract directories (e.g., cross-repo nodes)",
    )
    parser.add_argument(
        "--publisher-manifests-dir",
        type=Path,
        action="append",
        default=None,
        help="Producer topics.yaml inventory (default: runtime inventory for the full repository scan)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed wiring status",
    )
    args = parser.parse_args()

    dirs = [args.contracts_dir] + args.extra_contracts_dir
    errors, warnings = check_wiring_health(
        dirs,
        verbose=args.verbose,
        publisher_manifest_roots=args.publisher_manifests_dir,
    )

    # OMN-16795: the allowlists themselves must stay honest. Run this only here,
    # against the REAL contract tree — a caller scanning a partial/synthetic
    # directory has no business being told the whole allowlist is stale.
    errors.extend(
        check_allowlist_hygiene(
            allowlists={
                **_EXTERNAL_PUBLISHER_ALLOWLIST,
                **_BASELINE_DEAD_LETTER_ALLOWLIST,
            },
            subscribed_topics=collect_subscribed_topics(dirs),
            today=datetime.now(UTC).date(),
            horizon_days=expiry_horizon_days(current_event_name()),
        )
    )

    if warnings:
        print(f"\nWARNINGS ({len(warnings)} orphan publish topics):")
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print(f"\n{'=' * 60}")
        print(f"WIRING HEALTH: FAIL ({len(errors)} problems)")
        print(f"{'=' * 60}")
        for e in errors:
            print(f"  - {e}")
        print("\nDEAD_LETTER: a contract declares a subscription but no contract or")
        print("runtime manifest declares its publisher. Fix: declare the topic in")
        print(
            "the actual publisher's contract or topics.yaml inventory, or allowlist it if the publisher is"
        )
        print("external (webhook, CLI, cross-repo).")
        print("\nEXPIRED / MALFORMED / STALE: an allowlist entry is no longer honest")
        print("(OMN-16795). Fix the underlying gap, renew with a FRESH reason and")
        print("expiry saying what changed, or delete the entry. Do NOT bulk-extend:")
        print("a date nobody re-verified is what made this list unbounded.")
        return 1

    print("WIRING HEALTH: PASS (no dead-letter subscriptions, allowlists clean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

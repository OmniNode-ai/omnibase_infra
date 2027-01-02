# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The grant derivation expresses prefixed group grants and the describe-only wildcard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from omnibase_core.event_bus.util_consumer_group import compute_consumer_group_id
from omnibase_core.models.event_bus.model_bus_binding import ModelBusBinding
from omnibase_core.models.event_bus.model_bus_group_describe import (
    ModelBusGroupDescribe,
)
from omnibase_infra.handlers.handler_broker_grant_derive.handler import (
    HandlerBrokerGrantDerive,
)
from omnibase_infra.models.security.model_broker_grant import (
    ModelBrokerGrant,
)
from omnibase_infra.models.security.model_broker_grant_bindings import (
    ModelBrokerGrantBindings,
)
from omnibase_infra.models.security.model_broker_grant_derivation import (
    ModelBrokerGrantDerivation,
)
from omnibase_infra.models.security.model_broker_group_prefix import (
    ModelBrokerGroupPrefix,
)
from omnibase_infra.runtime.gateway_forwarder import (
    build_gateway_transports,
    load_gateway_forwarder_runtime_config,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).parents[4]
BINDINGS = ROOT / "deploy/lab/developer-principal-bindings.yaml"
DERIVED = ROOT / "deploy/lab/developer-principal-derived-grants.json"
LANE_MIRROR_OVERLAY = ROOT / "docker/lane-overlays/local.lane-mirror.example.yaml"
LANE_MIRROR_CREDENTIALS = (
    ROOT / "docker/lane-overlays/local.lane-credentials.example.yaml"
)
LANE_MIRROR_BROKER = "lane.dev.kafka.broker"
# The compaction replies a principal reads from its own topic (OMN-22103). `{principal}`
# is the principal the issuer issues for, resolved per principal, so no principal's
# ACL names another's reply topic.
COMPACTION_PRINCIPAL_REPLY_TOPICS: tuple[str, ...] = (
    "onex.cmd.omniintelligence.context-compaction-package-for-{principal}.v1",
    "onex.evt.omnimarket.context-compaction-prepared-for-{principal}.v1",
    "onex.evt.omnimarket.context-compaction-fallback-for-{principal}.v1",
)

# The grants `deploy/lab/developer-principal-grants.yaml` typed by hand until
# OMN-19975, spelled here as that file spelled them: (resource, name, pattern,
# operations). The derivation must reproduce exactly this set from the bindings.
TYPED_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "topic",
        "onex.cmd.omnimarket.delegate-skill.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.delegate-skill-completed.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.delegate-skill-failed.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    ("group", "local.omnibase_core.runtime_local_", "prefixed", ("read", "describe")),
    (
        "topic",
        "onex.cmd.omnimarket.work-ledger-append-from-{principal}.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.work-ledger-append-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.work-ledger-append-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "group",
        "local.omnimarket.work_ledger_append_client.consume.v1.",
        "prefixed",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimarket.pr-handoff-requested.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.pr-handoff-accepted.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.pr-handoff-handed-off.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.pr-handoff-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    ("group", "pr-handoff-request.", "prefixed", ("read", "describe")),
    (
        "topic",
        "onex.cmd.omnimarket.github-repo-gateway-read-requested.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.github-repo-gateway-read-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "group",
        "local.omnimarket.scm_command_client.consume.v1.",
        "prefixed",
        ("read", "describe"),
    ),
    ("group", "*", "literal", ("describe",)),
)
# The grants added by declaring a binding after OMN-19975 (OMN-21045): the memory
# lifecycle proof publishes expire-memory and reads the two outcomes under its own
# group prefix. The pr-polish start command and its two result topics (OMN-21034): the
# group they are read under is the `local.omnibase_core.runtime_local_` prefix above.
# The morning ground-state run (OMN-20673) adds its start command, its two terminals,
# the delegation request and the reply under the morning_phase reply group.
# The morning friction sweep caller (OMN-21400) adds its start command, its two terminals read
# and the reply group prefix of its per-call request_response instance. The omnimarket sweep
# node's start command and two terminals are read under that same prefix.
# The DoD closeout proof (OMN-21048) publishes the decide command and reads
# its decided event under its own group prefix.
# The laptop lane mirror (OMN-19983) writes, as the machine's issued principal, the
# delegation topic set its overlay selects onto the dev lane.
DECLARED_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "topic",
        "onex.cmd.omnimarket.work-ledger-query-requested.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimarket.work-ledger-point-query-requested.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.work-ledger-query-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "group",
        "local.omnimarket.work_ledger_query_client.consume.v1.",
        "prefixed",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimarket.pr-polish-start.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.pr-polish-phase-transition.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.pr-polish-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimemory.expire-memory.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimemory.memory-expired.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimemory.lifecycle-transition-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "group",
        "local.omnimemory.memory_lifecycle_probe.consume.v1.",
        "prefixed",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimarket.morning-ground-state-start.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.morning-ground-state-completed.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.morning-ground-state-failed.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnibase-infra.delegation-request.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-infra.delegation-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-infra.delegation-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    ("group", "local.rr.morning_phase.", "prefixed", ("read", "describe")),
    (
        "topic",
        "onex.cmd.omnibase-internal.morning-friction-sweep.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-internal.morning-friction-sweep-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-internal.morning-friction-sweep-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    ("group", "local.rr.friction-run-", "prefixed", ("read", "describe")),
    (
        "topic",
        "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.morning-friction-sweep-completed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.morning-friction-sweep-failed.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omnimarket.dod-closeout-sweep-decide-requested.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.dod-closeout-sweep-decided.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "group",
        "local.omnimarket.dod_closeout_probe.consume.v1.",
        "prefixed",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.projection-delegation-applied.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-infra.delegation-completed.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnibase-infra.delegation-failed.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.evt.omniintelligence.llm-call-completed.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omniintelligence.context-compaction-requested.v1",
        "literal",
        ("write", "describe"),
    ),
    (
        "topic",
        "onex.cmd.omniintelligence.context-compaction-package.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.context-compaction-prepared.v1",
        "literal",
        ("read", "describe"),
    ),
    (
        "topic",
        "onex.evt.omnimarket.context-compaction-fallback.v1",
        "literal",
        ("read", "describe"),
    ),
    *(
        ("topic", template, "literal", ("read", "describe"))
        for template in COMPACTION_PRINCIPAL_REPLY_TOPICS
    ),
    ("group", "receipt-mode-client.", "prefixed", ("read", "describe")),
)
# The landing decision chain (OMN-23395): the piece 9 chain tests serve the landing decision
# node over the dev lane as the machine's issued principal, so it produces and consumes the
# node's command topic, its success terminal and (OMN-23459) its failure terminal, each read
# under a run-named group prefix.
LANDING_DECISION_COMMAND = "onex.cmd.omnimarket.pr-landing-decision-requested.v1"
LANDING_DECISION_SUCCESS = "onex.evt.omnimarket.pr-landing-decision-completed.v1"
LANDING_DECISION_FAILURE = "onex.evt.omnimarket.pr-landing-decision-failed.v1"
LANDING_DECISION_GROUP_PREFIXES: tuple[str, ...] = (
    "landing-chain-node-",
    "landing-chain-controller-",
)
LANDING_DECISION_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", LANDING_DECISION_COMMAND, "literal", ("read", "write", "describe")),
    ("topic", LANDING_DECISION_SUCCESS, "literal", ("read", "write", "describe")),
    ("topic", LANDING_DECISION_FAILURE, "literal", ("read", "write", "describe")),
    *(
        ("group", prefix, "prefixed", ("read", "describe"))
        for prefix in LANDING_DECISION_GROUP_PREFIXES
    ),
)
# The landing snapshot record (OMN-23458): the snapshot step runs on the controller's
# host as the host's issued principal, so it produces the record topic each tick and its
# failure terminal; the tick orchestrator and the snapshot-to-orchestrator join test
# consume the record topic under their run-named groups. The principal holds no read on
# the failure terminal.
LANDING_SNAPSHOT_RECORD = "onex.evt.omnimarket.pr-landing-tick-facts-recorded.v1"
LANDING_SNAPSHOT_FAILED = "onex.evt.omnimarket.pr-landing-snapshot-failed.v1"
LANDING_SNAPSHOT_GROUP_PREFIXES: tuple[str, ...] = (
    "landing-snapshot-join-",
    "landing-tick-orchestrator-",
)
LANDING_SNAPSHOT_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", LANDING_SNAPSHOT_RECORD, "literal", ("read", "write", "describe")),
    ("topic", LANDING_SNAPSHOT_FAILED, "literal", ("write", "describe")),
    *(
        ("group", prefix, "prefixed", ("read", "describe"))
        for prefix in LANDING_SNAPSHOT_GROUP_PREFIXES
    ),
)
# The tick orchestrator's compared events (OMN-23458): the tick orchestrator publishes each
# tick's compared result and its compare failure through the declared bus publisher. The
# principal writes both and reads neither: nothing on this principal consumes them.
LANDING_TICK_COMPARED = "onex.evt.omnimarket.pr-landing-tick-compared.v1"
LANDING_TICK_COMPARE_FAILED = "onex.evt.omnimarket.pr-landing-tick-compare-failed.v1"
LANDING_TICK_COMPARED_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", LANDING_TICK_COMPARED, "literal", ("write", "describe")),
    ("topic", LANDING_TICK_COMPARE_FAILED, "literal", ("write", "describe")),
)
# The host job claim run record (OMN-26302): the host tick publishes one record per run on this topic
# through the declared bus publisher as the host's issued principal. It writes and reads nothing back.
HOST_JOB_CLAIM_RUN_COMPLETED = "onex.evt.omnimarket.host-job-claim-run-completed.v1"
HOST_JOB_CLAIM_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", HOST_JOB_CLAIM_RUN_COMPLETED, "literal", ("write", "describe")),
)
# The lane ticket mint (OMN-23410): a lab lane's principal asks the ticket node for the child
# ticket its pull request needs. It writes the node's command topic and reads the completed and
# failed terminals; it gets no write on either terminal, so it cannot answer for the node.
TICKET_WRITE_COMMAND = "onex.cmd.omnimarket.linear-ticket-write-requested.v1"
TICKET_WRITE_COMPLETED = "onex.evt.omnimarket.linear-ticket-write-completed.v1"
TICKET_WRITE_FAILED = "onex.evt.omnimarket.linear-ticket-write-failed.v1"
TICKET_WRITE_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", TICKET_WRITE_COMMAND, "literal", ("write", "describe")),
    ("topic", TICKET_WRITE_COMPLETED, "literal", ("read", "describe")),
    ("topic", TICKET_WRITE_FAILED, "literal", ("read", "describe")),
)
# The floor projection snapshots (OMN-23402): the controller host's owner map publisher
# and each host's overlay store fleet reader publish a snapshot of their projection on
# the two topics, and the floor's projection reader reads both from the earliest
# retained offset under a fresh group per pass. The prefix is the grant for those
# groups, and no other onex.snapshot.projection.* topic is granted.
FLOOR_OWNER_MAP = "onex.snapshot.projection.floor-owner-map.v1"
FLOOR_OVERLAY_STORE_FLEET = "onex.snapshot.projection.floor-overlay-store-fleet.v1"
FLOOR_PROJECTION_GROUP_PREFIX = "node_floor_projection_read_effect."
FLOOR_PROJECTION_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", FLOOR_OWNER_MAP, "literal", ("read", "write", "describe")),
    ("topic", FLOOR_OVERLAY_STORE_FLEET, "literal", ("read", "write", "describe")),
    ("group", FLOOR_PROJECTION_GROUP_PREFIX, "prefixed", ("read", "describe")),
)
# The floor task ticket mint (OMN-23471): a lab lane's principal asks the floor task
# ticket node (omnimarket node_floor_task_ticket_effect) for the one ticket of a floor
# task. It writes the node's command topic and reads the completed terminal under the
# per-call group `local.omnibase_core.cli_run_node.consume.v1.<id>` that run-node
# derives; it gets no write on the terminal, so it cannot answer for the node, and
# no grant on any Linear credential.
FLOOR_TASK_TICKET_COMMAND = "onex.cmd.omnimarket.floor-task-ticket-mint-requested.v1"
FLOOR_TASK_TICKET_COMPLETED = "onex.evt.omnimarket.floor-task-ticket-mint-completed.v1"
FLOOR_TASK_TICKET_GROUP_PREFIX = "local.omnibase_core.cli_run_node.consume.v1."
FLOOR_TASK_TICKET_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", FLOOR_TASK_TICKET_COMMAND, "literal", ("write", "describe")),
    ("topic", FLOOR_TASK_TICKET_COMPLETED, "literal", ("read", "describe")),
    ("group", FLOOR_TASK_TICKET_GROUP_PREFIX, "prefixed", ("read", "describe")),
)
# The lane work orchestrator from a worker lane (OMN-27556): the principal writes the node's
# ingress and reads the three result topics under the run-node group prefix granted above.
# It gets no write on the result topics, so it cannot answer for the node.
LANE_WORK_EVENT = "onex.cmd.omnimarket.lane-work-event.v1"
LANE_WORK_RESULT_TOPICS: tuple[str, ...] = (
    "onex.evt.omnimarket.lane-work-step-completed.v1",
    "onex.evt.omnimarket.lane-work-transition.v1",
    "onex.evt.omnimarket.lane-work-terminal.v1",
)
LANE_WORK_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("topic", LANE_WORK_EVENT, "literal", ("write", "describe")),
) + tuple(
    ("topic", topic, "literal", ("read", "describe"))
    for topic in LANE_WORK_RESULT_TOPICS
)
# The Claude Code hook edge (OMN-17427): a developer machine's emit drainer publishes
# its own hook events to the dev lane, so the lab projections (claude_hook_events among
# them) see every person's sessions and not only the operator's. These are the
# `onex.evt.omniclaude.*` observability topics the operator's own hook principal holds,
# produce only. No READ, and no `onex.cmd.*` hook topic: the command topics carry full
# prompts and content and stay a separate, consented grant.
HOOK_EDGE_TOPICS: tuple[str, ...] = (
    "onex.evt.omniclaude.agent-actions.v1",
    "onex.evt.omniclaude.agent-status.v1",
    "onex.evt.omniclaude.correlation-trace.v1",
    "onex.evt.omniclaude.delegation-shadow-comparison.v1",
    "onex.evt.omniclaude.dod-guard-fired.v1",
    "onex.evt.omniclaude.friction-observed.v1",
    "onex.evt.omniclaude.hook-event.v1",
    "onex.evt.omniclaude.hook-health-error.v1",
    "onex.evt.omniclaude.intent-commit-bound.v1",
    "onex.evt.omniclaude.llm-routing-decision.v1",
    "onex.evt.omniclaude.llm-routing-fallback.v1",
    "onex.evt.omniclaude.pattern-enforcement.v1",
    "onex.evt.omniclaude.phase-metrics.v1",
    "onex.evt.omniclaude.prompt-submitted.v1",
    "onex.evt.omniclaude.pr-validation-rollup.v1",
    "onex.evt.omniclaude.routing-decision.v1",
    "onex.evt.omniclaude.routing-feedback.v1",
    "onex.evt.omniclaude.session-ended.v1",
    "onex.evt.omniclaude.session-outcome.v1",
    "onex.evt.omniclaude.session-started.v1",
    "onex.evt.omniclaude.skill-completed.v1",
    "onex.evt.omniclaude.skill-invoked.v1",
    "onex.evt.omniclaude.skill-started.v1",
    "onex.evt.omniclaude.static-context-edit-detected.v1",
    "onex.evt.omniclaude.team-evidence-written.v1",
    "onex.evt.omniclaude.team-task-assigned.v1",
    "onex.evt.omniclaude.team-task-completed.v1",
    "onex.evt.omniclaude.team-task-progress.v1",
    "onex.evt.omniclaude.tool-executed.v1",
)
HOOK_EDGE_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = tuple(
    ("topic", topic, "literal", ("write", "describe")) for topic in HOOK_EDGE_TOPICS
)
# The compaction receipt-mode replies (OMN-21099): the Claude Code hook's `compaction`
# binding awaits these three topics (node_claude_code_hook_adapter_effect contract,
# `awaited_events`) through HandlerReceiptModePublishAwait, each under a fresh group
# `receipt-mode-client.<12 hex>`. READ and DESCRIBE only on the replies; the client
# publishes its request to the command topic below, WRITE and DESCRIBE.
COMPACTION_COMMAND_TOPIC = "onex.cmd.omniintelligence.context-compaction-requested.v1"
COMPACTION_REPLY_TOPICS: tuple[str, ...] = (
    "onex.cmd.omniintelligence.context-compaction-package.v1",
    "onex.evt.omnimarket.context-compaction-prepared.v1",
    "onex.evt.omnimarket.context-compaction-fallback.v1",
)
BROKER = "dev"


# The machine supplement (OMN-21622): only trusted machine overlay rows receive
# these grants. The hook-emit drainer publishes the twelve work-ledger row events and its credential
# registration and revocation. Produce only.
MACHINE_PROFILE_TOPICS: tuple[str, ...] = (
    "onex.evt.omnimarket.credential-registered.v1",
    "onex.evt.omnimarket.credential-revoked.v1",
    *(
        f"onex.evt.omnimarket.work-ledger-{kind}.v1"
        for kind in (
            "ack",
            "claim",
            "correction",
            "friction",
            "hold",
            "msg",
            "operator-consent",
            "release",
            "ruling",
            "status",
            "terminal",
            "terminal-refused",
        )
    ),
)
MACHINE_PROFILE_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = tuple(
    ("topic", topic, "literal", ("write", "describe"))
    for topic in MACHINE_PROFILE_TOPICS
)


PORT_GATE_RECORD_GRANTS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "topic",
        "onex.evt.omnimarket.quality-gate-record.v1",
        "literal",
        ("read", "write", "describe"),
    ),
    ("group", "port-gate-record-roundtrip-", "prefixed", ("read", "describe")),
)


def typed_rows() -> set[tuple[str, str, str, str, str]]:
    return {
        (BROKER, resource.upper(), name, pattern.upper(), operation.upper())
        for resource, name, pattern, operations in (
            TYPED_GRANTS
            + DECLARED_GRANTS
            + LANDING_DECISION_GRANTS
            + LANDING_SNAPSHOT_GRANTS
            + LANDING_TICK_COMPARED_GRANTS
            + HOST_JOB_CLAIM_GRANTS
            + TICKET_WRITE_GRANTS
            + FLOOR_PROJECTION_GRANTS
            + FLOOR_TASK_TICKET_GRANTS
            + LANE_WORK_GRANTS
            + HOOK_EDGE_GRANTS
            + PORT_GATE_RECORD_GRANTS
        )
        for operation in operations
    }


def derive(bindings: ModelBrokerGrantBindings) -> set[tuple[str, str, str, str, str]]:
    return {
        (g.broker, g.resource_type, g.resource, g.pattern, g.operation)
        for g in HandlerBrokerGrantDerive().handle(bindings).grants
    }


def shipped_bindings() -> ModelBrokerGrantBindings:
    return ModelBrokerGrantBindings.model_validate(yaml.safe_load(BINDINGS.read_text()))


def test_bindings_derive_exactly_the_grants_that_were_typed_by_hand() -> None:
    assert derive(shipped_bindings()) == typed_rows()


def lane_mirror_rows() -> set[tuple[str, str, str, str, str]]:
    """The grants the shipped laptop lane-mirror overlay derives on the dev lane broker."""
    config = load_gateway_forwarder_runtime_config(
        LANE_MIRROR_OVERLAY,
        broker_ref_map_path=None,
        lane_credential_map_path=LANE_MIRROR_CREDENTIALS,
    )
    resolved, _ = build_gateway_transports(config)
    return {
        (BROKER, g.resource_type, g.resource, g.pattern, g.operation)
        for g in HandlerBrokerGrantDerive().handle(resolved).grants
        if g.broker == LANE_MIRROR_BROKER
    }


def test_the_issued_principal_holds_every_dev_grant_the_laptop_lane_mirror_derives() -> (
    None
):
    """The laptop forwarder writes the lab lane as the machine's issued principal.

    Falsifier: drop a delegation produce binding from the bindings file and the
    mirrored topic it covers is named missing here.
    """
    mirror = lane_mirror_rows()
    config = load_gateway_forwarder_runtime_config(
        LANE_MIRROR_OVERLAY,
        broker_ref_map_path=None,
        lane_credential_map_path=LANE_MIRROR_CREDENTIALS,
    )
    assert config.forwarder.lane_mirror is not None
    mirrored = set(config.forwarder.lane_mirror.topics)
    # Positive control: the overlay derives a write for every mirrored topic, so an
    # empty derivation cannot pass the subset check below.
    assert {r[2] for r in mirror if r[4] == "WRITE"} == mirrored
    assert sorted(mirror - derive(shipped_bindings())) == []


def test_the_laptop_lane_mirror_writes_only_the_mirrored_topics() -> None:
    """The lane-mirror grants are topic WRITE and DESCRIBE, never a read or a group."""
    assert {(r[1], r[3], r[4]) for r in lane_mirror_rows()} == {
        ("TOPIC", "LITERAL", "WRITE"),
        ("TOPIC", "LITERAL", "DESCRIBE"),
    }


def test_the_memory_lifecycle_grants_are_declared_and_nothing_wider() -> None:
    """The proof may publish expire-memory and read two outcomes, not the memory topics."""
    rows = derive(shipped_bindings())
    memory_topics = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if resource_type == "TOPIC" and ".omnimemory." in resource
    }
    assert memory_topics == {
        ("TOPIC", "onex.cmd.omnimemory.expire-memory.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnimemory.expire-memory.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimemory.memory-expired.v1", "READ"),
        ("TOPIC", "onex.evt.omnimemory.memory-expired.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimemory.lifecycle-transition-failed.v1", "READ"),
        ("TOPIC", "onex.evt.omnimemory.lifecycle-transition-failed.v1", "DESCRIBE"),
    }


def test_the_pr_polish_grants_start_it_and_read_both_phases_and_nothing_more() -> None:
    """A developer principal may start a polish and read its results, never write them."""
    rows = derive(shipped_bindings())
    polish = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "pr-polish" in resource
    }
    assert polish == {
        ("TOPIC", "onex.cmd.omnimarket.pr-polish-start.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnimarket.pr-polish-start.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimarket.pr-polish-phase-transition.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.pr-polish-phase-transition.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimarket.pr-polish-completed.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.pr-polish-completed.v1", "DESCRIBE"),
    }
    # The result group is covered by the runtime_local_ prefix the principal holds, so
    # the polish adds no group row.
    assert not any(
        resource_type == "GROUP" and "polish" in resource
        for _, resource_type, resource, _, _ in rows
    )


def test_the_morning_grants_are_declared_and_nothing_wider() -> None:
    """The run may start the node, read and write its terminals, and delegate its phases."""
    rows = derive(shipped_bindings())
    morning = (
        {
            (resource_type, resource, operation)
            for _, resource_type, resource, _, operation in rows
            if "morning" in resource or "delegation" in resource
        }
        - {
            (resource_type, resource, operation)
            for _, resource_type, resource, _, operation in rows
            if "delegate-skill" in resource
            or "projection-delegation" in resource
            or resource in HOOK_EDGE_TOPICS
        }
        - {
            (resource_type, resource, operation)
            for _, resource_type, resource, _, operation in lane_mirror_rows()
            if operation == "WRITE"
        }
    )
    assert morning == {
        ("TOPIC", "onex.cmd.omnimarket.morning-ground-state-start.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnimarket.morning-ground-state-start.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-completed.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-completed.v1", "WRITE"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-completed.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-failed.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-failed.v1", "WRITE"),
        ("TOPIC", "onex.evt.omnimarket.morning-ground-state-failed.v1", "DESCRIBE"),
        ("TOPIC", "onex.cmd.omnibase-infra.delegation-request.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnibase-infra.delegation-request.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnibase-infra.delegation-completed.v1", "READ"),
        ("TOPIC", "onex.evt.omnibase-infra.delegation-completed.v1", "DESCRIBE"),
        ("TOPIC", "onex.evt.omnibase-infra.delegation-failed.v1", "READ"),
        ("TOPIC", "onex.evt.omnibase-infra.delegation-failed.v1", "DESCRIBE"),
        ("GROUP", "local.rr.morning_phase.", "READ"),
        ("GROUP", "local.rr.morning_phase.", "DESCRIBE"),
        ("TOPIC", "onex.cmd.omnibase-internal.morning-friction-sweep.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnibase-internal.morning-friction-sweep.v1", "DESCRIBE"),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-completed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-completed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-failed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-failed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
            "WRITE",
        ),
        (
            "TOPIC",
            "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-completed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-completed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-failed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-failed.v1",
            "DESCRIBE",
        ),
    }


def test_the_friction_sweep_grants_start_it_read_both_terminals_and_write_neither() -> (
    None
):
    """The caller publishes the start command, reads under its own reply group prefix only."""
    rows = derive(shipped_bindings())
    friction = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "friction-sweep" in resource or "friction-run-" in resource
    }
    assert friction == {
        ("TOPIC", "onex.cmd.omnibase-internal.morning-friction-sweep.v1", "WRITE"),
        ("TOPIC", "onex.cmd.omnibase-internal.morning-friction-sweep.v1", "DESCRIBE"),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-completed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-completed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-failed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnibase-internal.morning-friction-sweep-failed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
            "WRITE",
        ),
        (
            "TOPIC",
            "onex.cmd.omnimarket.morning-friction-sweep-start.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-completed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-completed.v1",
            "DESCRIBE",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-failed.v1",
            "READ",
        ),
        (
            "TOPIC",
            "onex.evt.omnimarket.morning-friction-sweep-failed.v1",
            "DESCRIBE",
        ),
        ("GROUP", "local.rr.friction-run-", "READ"),
        ("GROUP", "local.rr.friction-run-", "DESCRIBE"),
    }


def test_the_dod_closeout_grants_are_declared_and_nothing_wider() -> None:
    """The proof may publish the decide command and read the decided event only."""
    rows = derive(shipped_bindings())
    closeout = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if resource_type == "TOPIC" and "dod-closeout" in resource
    }
    assert closeout == {
        (
            "TOPIC",
            "onex.cmd.omnimarket.dod-closeout-sweep-decide-requested.v1",
            "WRITE",
        ),
        (
            "TOPIC",
            "onex.cmd.omnimarket.dod-closeout-sweep-decide-requested.v1",
            "DESCRIBE",
        ),
        ("TOPIC", "onex.evt.omnimarket.dod-closeout-sweep-decided.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.dod-closeout-sweep-decided.v1", "DESCRIBE"),
    }


def test_the_landing_decision_grants_are_declared_and_nothing_wider() -> None:
    """The chain may produce and consume the decision command, its success terminal
    and its failure terminal.

    A prefix is the grant for the run-named groups, and the lab runtime's own group for
    the node starts with neither prefix.
    """
    rows = derive(shipped_bindings())
    landing = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "pr-landing-decision" in resource or "landing-chain" in resource
    }
    assert landing == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in LANDING_DECISION_GRANTS
        for operation in operations
    }
    assert {row[4] for row in rows if row[2] == LANDING_DECISION_FAILURE} == {
        "READ",
        "WRITE",
        "DESCRIBE",
    }
    runtime_group = "local.omnimarket.node_pr_landing_decision_compute.consume.v1"
    assert not any(
        runtime_group.startswith(prefix) for prefix in LANDING_DECISION_GROUP_PREFIXES
    )


def test_the_port_gate_record_grant_reads_and_writes_the_record_topic() -> None:
    """The port gate broker round trip publishes its record and reads it back.

    One topic, produce and consume, and one group prefix for the run-named reader.
    """
    rows = derive(shipped_bindings())
    gate = {
        (resource_type, resource, pattern, operation)
        for _, resource_type, resource, pattern, operation in rows
        if "quality-gate-record" in resource or "port-gate-record" in resource
    }
    topic = "onex.evt.omnimarket.quality-gate-record.v1"
    prefix = "port-gate-record-roundtrip-"
    assert gate == {
        ("TOPIC", topic, "LITERAL", "READ"),
        ("TOPIC", topic, "LITERAL", "WRITE"),
        ("TOPIC", topic, "LITERAL", "DESCRIBE"),
        ("GROUP", prefix, "PREFIXED", "READ"),
        ("GROUP", prefix, "PREFIXED", "DESCRIBE"),
    }


def test_the_landing_snapshot_grants_are_declared_and_nothing_wider() -> None:
    """The snapshot step may publish the record topic and its failure terminal.

    The orchestrator and the join test read the record under run-named groups, so the
    two prefixes are the grant for their reads. The lab runtime's own group for the
    tick orchestrator starts with neither prefix. The principal holds no read on the
    failure terminal.
    """
    rows = derive(shipped_bindings())
    snapshot = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "pr-landing-tick-facts" in resource
        or "pr-landing-snapshot" in resource
        or "landing-snapshot-join" in resource
        or "landing-tick-orchestrator" in resource
    }
    assert snapshot == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in LANDING_SNAPSHOT_GRANTS
        for operation in operations
    }
    assert not any(
        row[2] == LANDING_SNAPSHOT_FAILED and row[4] == "READ" for row in rows
    )
    runtime_group = "local.omnimarket.node_pr_landing_tick_orchestrator.consume.v1"
    assert not any(
        runtime_group.startswith(prefix) for prefix in LANDING_SNAPSHOT_GROUP_PREFIXES
    )


def test_the_tick_compared_grants_are_produce_only_and_nothing_wider() -> None:
    """The tick orchestrator writes its compared and compare-failed events; no read."""
    rows = derive(shipped_bindings())
    compared = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "pr-landing-tick-compare" in resource
    }
    assert compared == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in LANDING_TICK_COMPARED_GRANTS
        for operation in operations
    }
    assert not any(
        row[2] in (LANDING_TICK_COMPARED, LANDING_TICK_COMPARE_FAILED)
        and row[4] == "READ"
        for row in rows
    )


def test_the_host_job_claim_grants_are_produce_only_and_nothing_wider() -> None:
    """The host tick writes its run record; no read."""
    rows = derive(shipped_bindings())
    claim = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "host-job-claim" in resource
    }
    assert claim == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in HOST_JOB_CLAIM_GRANTS
        for operation in operations
    }
    assert not any(
        row[2] == HOST_JOB_CLAIM_RUN_COMPLETED and row[4] == "READ" for row in rows
    )


def test_the_lane_ticket_mint_grants_are_declared_and_nothing_wider() -> None:
    """A lane may write the ticket node's command and read its two terminals, and no more.

    The principal gets no write on either terminal, so it cannot answer a request for the node.
    """
    rows = derive(shipped_bindings())
    ticket = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "linear-ticket-write" in resource
    }
    assert ticket == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in TICKET_WRITE_GRANTS
        for operation in operations
    }
    assert not any(
        row[2] in (TICKET_WRITE_COMPLETED, TICKET_WRITE_FAILED) and row[4] == "WRITE"
        for row in rows
    )


def test_the_floor_task_ticket_grants_are_declared_and_nothing_wider() -> None:
    """A lane may write the node's command and read its completed terminal, and no more.

    The principal gets no write on the terminal, so it cannot answer a request for the
    node, and the lab runtime's own group for the node does not start with the prefix.
    """
    rows = derive(shipped_bindings())
    floor_task_ticket = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "floor-task-ticket-mint" in resource
        or resource.startswith(FLOOR_TASK_TICKET_GROUP_PREFIX)
    }
    assert floor_task_ticket == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in FLOOR_TASK_TICKET_GRANTS
        for operation in operations
    }
    assert not any(
        row[2] == FLOOR_TASK_TICKET_COMPLETED and row[4] == "WRITE" for row in rows
    )
    runtime_group = "local.omnimarket.node_floor_task_ticket_effect.consume.v1"
    assert not runtime_group.startswith(FLOOR_TASK_TICKET_GROUP_PREFIX)


def test_the_floor_projection_grants_are_declared_and_nothing_wider() -> None:
    """The lane may read and write the two floor snapshot topics and nothing wider.

    The prefix is the grant for the reader's fresh per-pass groups, and the lab
    runtime's own group for the reader does not start with it. No other
    onex.snapshot.projection.* topic is granted.
    """
    rows = derive(shipped_bindings())
    floor = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "projection.floor-" in resource
        or "node_floor_projection_read_effect" in resource
    }
    assert floor == {
        (resource.upper(), name, operation.upper())
        for resource, name, _, operations in FLOOR_PROJECTION_GRANTS
        for operation in operations
    }
    assert not any(
        resource_type == "TOPIC"
        and resource.startswith("onex.snapshot.projection.")
        and resource not in (FLOOR_OWNER_MAP, FLOOR_OVERLAY_STORE_FLEET)
        for _, resource_type, resource, _, _ in rows
    )
    runtime_group = "local.omnimarket.node_floor_projection_read_effect.consume.v1"
    assert not runtime_group.startswith(FLOOR_PROJECTION_GROUP_PREFIX)


def test_committed_derived_grants_are_the_nodes_output() -> None:
    committed = ModelBrokerGrantDerivation.model_validate_json(DERIVED.read_text())
    # Equality with the bindings alone also accepts a stale pair of files. Check
    # the shipped permissions independently before comparing the serialization.
    assert {
        (g.broker, g.resource_type, g.resource, g.pattern, g.operation)
        for g in committed.grants
    } == typed_rows()
    assert len(committed.grants) == len(typed_rows())
    derivation = HandlerBrokerGrantDerive().handle(shipped_bindings())
    assert DERIVED.read_text() == derivation.model_dump_json(indent=2) + "\n", (
        "developer-principal-derived-grants.json is not the node's output; regenerate: "
        'uv run python -c "import yaml; from omnibase_infra.handlers.handler_broker_grant_derive.handler '
        "import HandlerBrokerGrantDerive as H; from omnibase_infra.models.security."
        "model_broker_grant_bindings import "
        "ModelBrokerGrantBindings as B; print(H().handle(B.model_validate(yaml.safe_load("
        "open('deploy/lab/developer-principal-bindings.yaml')))).model_dump_json(indent=2))\" "
        "> deploy/lab/developer-principal-derived-grants.json"
    )


def consume(group: str, broker: str = BROKER) -> ModelBusBinding:
    return ModelBusBinding(
        broker=broker,
        physical_topic="fixture.topic",
        direction="consume",
        consumer_group=group,
    )


def test_a_consumed_group_under_a_prefix_gets_no_exact_grant() -> None:
    covered = ModelBrokerGrantBindings(
        principal="p",
        bindings=(consume("tail.call-1"),),
        group_prefixes=(ModelBrokerGroupPrefix(broker=BROKER, prefix="tail."),),
    )
    assert not any(row[1] == "GROUP" and row[3] == "LITERAL" for row in derive(covered))
    assert (BROKER, "GROUP", "tail.", "PREFIXED", "READ") in derive(covered)
    assert (BROKER, "GROUP", "tail.", "PREFIXED", "DESCRIBE") in derive(covered)


@pytest.mark.parametrize(
    ("prefix_broker", "prefix"), [("other", "tail."), (BROKER, "head.")]
)
def test_a_prefix_on_another_broker_or_another_name_covers_nothing(
    prefix_broker: str, prefix: str
) -> None:
    uncovered = ModelBrokerGrantBindings(
        principal="p",
        bindings=(consume("tail.call-1"),),
        group_prefixes=(ModelBrokerGroupPrefix(broker=prefix_broker, prefix=prefix),),
    )
    assert (BROKER, "GROUP", "tail.call-1", "LITERAL", "READ") in derive(uncovered)


def test_a_prefix_is_never_inferred_from_a_binding() -> None:
    plain = ModelBrokerGrantBindings(principal="p", bindings=(consume("tail.call-1"),))
    assert {row[3] for row in derive(plain)} == {"LITERAL"}


def test_the_wildcard_group_is_describe_only() -> None:
    inspect = ModelBrokerGrantBindings(
        principal="p",
        bindings=(),
        described_groups=(ModelBusGroupDescribe(broker=BROKER, group="*"),),
    )
    assert derive(inspect) == {(BROKER, "GROUP", "*", "LITERAL", "DESCRIBE")}
    with pytest.raises(ValidationError):
        HandlerBrokerGrantDerive().handle(
            ModelBrokerGrantBindings(principal="p", bindings=(consume("*"),))
        )


@pytest.mark.parametrize(
    ("resource_type", "operation", "pattern"),
    [
        ("TOPIC", "DESCRIBE", "LITERAL"),
        ("GROUP", "READ", "LITERAL"),
        ("GROUP", "DESCRIBE", "PREFIXED"),
    ],
)
def test_a_wildcard_grant_other_than_group_describe_is_not_a_grant(
    resource_type: str, operation: str, pattern: str
) -> None:
    with pytest.raises(ValidationError):
        ModelBrokerGrant.model_validate(
            {
                "broker": BROKER,
                "resource": "*",
                "resource_type": resource_type,
                "operation": operation,
                "pattern": pattern,
            }
        )


def test_the_contract_takes_the_prefix_carrying_input() -> None:
    contract = yaml.safe_load(
        (
            ROOT
            / "src/omnibase_infra/nodes/node_broker_grant_derive_compute/contract.yaml"
        ).read_text()
    )
    assert contract["input_model"]["name"] == "ModelBrokerGrantBindings"
    request = ModelBrokerGrantBindings.model_validate_json(
        shipped_bindings().model_dump_json()
    )
    assert request == shipped_bindings()


def test_the_delegation_terminal_readback_grants_read_one_topic_and_write_none() -> (
    None
):
    """The readback may read and describe the projection terminal, never write it."""
    rows = derive(shipped_bindings())
    readback = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if "projection-delegation" in resource
    }
    assert readback == {
        ("TOPIC", "onex.evt.omnimarket.projection-delegation-applied.v1", "READ"),
        ("TOPIC", "onex.evt.omnimarket.projection-delegation-applied.v1", "DESCRIBE"),
    }


def test_the_hook_edge_grants_produce_only_hook_events() -> None:
    """A developer machine may publish its hook events and read none of them back."""
    rows = derive(shipped_bindings())
    hook_edge = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if resource_type == "TOPIC" and ".omniclaude." in resource
    }
    assert hook_edge == {
        ("TOPIC", topic, operation)
        for topic in HOOK_EDGE_TOPICS
        for operation in ("WRITE", "DESCRIBE")
    }
    assert "onex.evt.omniclaude.hook-event.v1" in HOOK_EDGE_TOPICS


def test_the_non_mirror_omniintelligence_grants_are_exactly_compaction() -> None:
    """The mirror and compaction are independently checked exceptions."""
    rows = derive(shipped_bindings())
    mirror = {(r[1], r[2]) for r in lane_mirror_rows()}
    # The only omniintelligence topics outside the mirror are the compaction request and
    # the one omniintelligence-named compaction reply; the exclusion is exact, not a
    # blanket pass for anything compaction-shaped.
    non_mirror_omniintelligence = {
        resource
        for _, resource_type, resource, _, _ in rows
        if resource_type == "TOPIC"
        and "omniintelligence" in resource
        and (resource_type, resource) not in mirror
    }
    assert non_mirror_omniintelligence == {
        COMPACTION_COMMAND_TOPIC,
        *(t for t in COMPACTION_REPLY_TOPICS if "omniintelligence" in t),
        *(t for t in COMPACTION_PRINCIPAL_REPLY_TOPICS if "omniintelligence" in t),
    }


def test_the_compaction_replies_grant_read_on_three_topics_and_one_group_prefix() -> (
    None
):
    """The receipt-mode client reads its replies, never writes them, and writes its request."""
    rows = derive(shipped_bindings())
    compaction = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if ("context-compaction" in resource and resource != COMPACTION_COMMAND_TOPIC)
        or resource.startswith("receipt-mode")
    }
    compaction_command = {
        (resource_type, resource, operation)
        for _, resource_type, resource, _, operation in rows
        if resource == COMPACTION_COMMAND_TOPIC
    }
    assert compaction == {
        (resource_type, resource, operation)
        for resource_type, resource in (
            *(("TOPIC", topic) for topic in COMPACTION_REPLY_TOPICS),
            *(("TOPIC", topic) for topic in COMPACTION_PRINCIPAL_REPLY_TOPICS),
            ("GROUP", "receipt-mode-client."),
        )
        for operation in ("READ", "DESCRIBE")
    }
    assert COMPACTION_COMMAND_TOPIC not in COMPACTION_REPLY_TOPICS
    assert compaction_command == {
        ("TOPIC", COMPACTION_COMMAND_TOPIC, "WRITE"),
        ("TOPIC", COMPACTION_COMMAND_TOPIC, "DESCRIBE"),
    }


@pytest.mark.parametrize("suffix", ["000000000000", "abcdef123456", "ffffffffffff"])
def test_compaction_replies_use_prefix_grants_for_concrete_runtime_groups(
    suffix: str,
) -> None:
    """Real per-call groups produce the same prefix rows as the representative binding."""
    shipped = shipped_bindings()
    concrete = shipped.model_copy(
        update={
            "bindings": tuple(
                binding.model_copy(
                    update={"consumer_group": f"receipt-mode-client.{suffix}"}
                )
                if binding.physical_topic
                in (*COMPACTION_REPLY_TOPICS, *COMPACTION_PRINCIPAL_REPLY_TOPICS)
                else binding
                for binding in shipped.bindings
            )
        }
    )
    assert derive(concrete) == derive(shipped)
    assert not any(
        row[1] == "GROUP" and row[2] == f"receipt-mode-client.{suffix}"
        for row in derive(concrete)
    )


def test_compaction_replies_add_only_the_declared_dev_grants() -> None:
    """Removing the compaction declarations removes exactly sixteen ACL rows."""
    shipped = shipped_bindings()
    topics = {
        COMPACTION_COMMAND_TOPIC,
        *COMPACTION_REPLY_TOPICS,
        *COMPACTION_PRINCIPAL_REPLY_TOPICS,
    }
    without = shipped.model_copy(
        update={
            "bindings": tuple(
                binding
                for binding in shipped.bindings
                if binding.physical_topic not in topics
            ),
            "group_prefixes": tuple(
                prefix
                for prefix in shipped.group_prefixes
                if prefix.prefix != "receipt-mode-client."
            ),
        }
    )
    expected = (
        {
            (BROKER, "TOPIC", topic, "LITERAL", operation)
            for topic in (*COMPACTION_REPLY_TOPICS, *COMPACTION_PRINCIPAL_REPLY_TOPICS)
            for operation in ("READ", "DESCRIBE")
        }
        | {
            (BROKER, "TOPIC", COMPACTION_COMMAND_TOPIC, "LITERAL", operation)
            for operation in ("WRITE", "DESCRIBE")
        }
        | {
            (BROKER, "GROUP", "receipt-mode-client.", "PREFIXED", operation)
            for operation in ("READ", "DESCRIBE")
        }
    )
    assert derive(shipped) - derive(without) == expected
    assert derive(without) - derive(shipped) == set()
    assert len(expected) == 16
    assert not any(row[0] != BROKER for row in expected)


def test_compaction_replies_are_not_implicitly_granted_to_other_principals() -> None:
    """The compute handler derives only the bindings supplied for that principal."""
    unrelated = ModelBrokerGrantBindings(
        principal="unrelated-service", bindings=(consume("unrelated-group", "prod"),)
    )
    rows = derive(unrelated)
    assert rows == {
        ("prod", "TOPIC", "fixture.topic", "LITERAL", "READ"),
        ("prod", "TOPIC", "fixture.topic", "LITERAL", "DESCRIBE"),
        ("prod", "GROUP", "unrelated-group", "LITERAL", "READ"),
    }


def test_developer_principal_query_acl_grants_are_exact_and_client_scoped() -> None:
    """A query writes one request and reads one terminal under its own prefix.

    OMN-23418: the same prefix reads the request topic too (READ is the one added row), so
    the seam deadline probe can measure when a request reached the broker; the client still
    produces no result and the runtime's own group is not under the prefix.
    """
    bindings = shipped_bindings()
    prefix = "local.omnimarket.work_ledger_query_client.consume.v1."
    request = "onex.cmd.omnimarket.work-ledger-query-requested.v1"
    terminal = "onex.evt.omnimarket.work-ledger-query-completed.v1"
    query_bindings = tuple(
        binding
        for binding in bindings.bindings
        if binding.physical_topic in (request, terminal)
    )
    assert {
        (
            binding.broker,
            binding.physical_topic,
            binding.direction,
            binding.consumer_group,
        )
        for binding in query_bindings
    } == {
        (BROKER, request, "produce", None),
        (BROKER, request, "consume", prefix + "call"),
        (BROKER, terminal, "consume", prefix + "call"),
    }
    before = bindings.model_copy(
        update={
            "bindings": tuple(b for b in bindings.bindings if b not in query_bindings),
            "group_prefixes": tuple(
                p for p in bindings.group_prefixes if p.prefix != prefix
            ),
        }
    )
    expected = {
        (BROKER, "TOPIC", request, "LITERAL", "WRITE"),
        (BROKER, "TOPIC", request, "LITERAL", "READ"),
        (BROKER, "TOPIC", request, "LITERAL", "DESCRIBE"),
        (BROKER, "TOPIC", terminal, "LITERAL", "READ"),
        (BROKER, "TOPIC", terminal, "LITERAL", "DESCRIBE"),
        (BROKER, "GROUP", prefix, "PREFIXED", "READ"),
        (BROKER, "GROUP", prefix, "PREFIXED", "DESCRIBE"),
    }
    after = derive(bindings)
    assert after - derive(before) == expected
    assert derive(before) - after == set()
    assert len(after) == len(derive(before)) + len(expected)
    committed = {
        (g["broker"], g["resource_type"], g["resource"], g["pattern"], g["operation"])
        for g in json.loads(DERIVED.read_text())["grants"]
    }
    assert committed == after


def test_developer_principal_query_acl_prefix_is_the_derived_client_group() -> None:
    """The query prefix is core's derived client group and covers no runtime group."""
    query_client = compute_consumer_group_id(
        env="local",
        service="omnimarket",
        node_name="work_ledger_query_client",
        version="v1",
    )
    append_client = compute_consumer_group_id(
        env="local",
        service="omnimarket",
        node_name="work_ledger_append_client",
        version="v1",
    )
    query_node = compute_consumer_group_id(
        env="local",
        service="omnimarket",
        node_name="work_ledger_query_effect",
        version="v1",
    )
    dev_prefixes = [
        p.prefix for p in shipped_bindings().group_prefixes if p.broker == BROKER
    ]
    assert f"{query_client}." in dev_prefixes
    assert f"{append_client}." in dev_prefixes
    # A PREFIXED group ACL covers a group whose id starts with the prefix.
    covering = [p for p in dev_prefixes if f"{query_client}.call".startswith(p)]
    assert covering == [f"{query_client}."]
    for group in (query_node, f"{query_node}.worker"):
        assert not any(group.startswith(prefix) for prefix in dev_prefixes), group
    assert not f"{append_client}.call".startswith(f"{query_client}.")


def test_h105_scm_pr_create_derived_file_is_exactly_the_nodes_output() -> None:
    source = ROOT / "deploy/lab/h105-scm-pr-create-bindings.yaml"
    bindings = ModelBrokerGrantBindings.model_validate(
        yaml.safe_load(source.read_text())
    )
    derived = source.with_name("h105-scm-pr-create-derived-grants.json")
    assert bindings.principal == "dev-jonah-omnibook"
    assert (
        derived.read_text()
        == HandlerBrokerGrantDerive().handle(bindings).model_dump_json(indent=2) + "\n"
    )
    assert derive(bindings) == {
        ("dev", resource_type, resource, pattern, operation)
        for resource_type, resource, pattern in (
            ("TOPIC", "onex.evt.omnimarket.github-repo-write-completed.v1", "LITERAL"),
            ("TOPIC", "onex.evt.omnimarket.github-repo-write-failed.v1", "LITERAL"),
            ("GROUP", "local.omnimarket.scm_command_client.consume.v1.", "PREFIXED"),
        )
        for operation in ("READ", "DESCRIBE")
    } | {
        (
            "dev",
            "TOPIC",
            "onex.cmd.omnimarket.github-repo-write-requested.v1",
            "LITERAL",
            operation,
        )
        for operation in ("WRITE", "DESCRIBE")
    }


def test_machine_supplement_is_independently_derived_and_never_shared() -> None:
    bindings = ModelBrokerGrantBindings.model_validate(
        yaml.safe_load(
            (ROOT / "deploy/lab/machine-principal-bindings.yaml").read_text()
        )
    )
    expected = {
        (BROKER, "TOPIC", topic, "LITERAL", op)
        for topic in MACHINE_PROFILE_TOPICS
        for op in ("WRITE", "DESCRIBE")
    }
    assert derive(bindings) == expected
    assert not derive(shipped_bindings()) & expected
    committed = ROOT / "deploy/lab/machine-principal-derived-grants.json"
    assert (
        committed.read_text()
        == HandlerBrokerGrantDerive().handle(bindings).model_dump_json(indent=2) + "\n"
    )

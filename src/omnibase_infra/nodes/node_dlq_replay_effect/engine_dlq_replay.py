# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Reusable DLQ replay engine for the contract-native replay node (OMN-12619).

This module owns the Kafka I/O surface and the replay eligibility predicate.
It is the relocated, importable home of the engine that previously lived in
``scripts/dlq_replay.py`` (``DLQConsumer``, ``DLQProducer``, ``should_replay``,
``generate_replay_correlation_id``). The CLI script now imports from here, and
the node handler drives this engine end-to-end.

What is net-new for OMN-12619:
    - ``DLQQuarantineProducer``: publishes non-replayable messages to
      ``onex.dlq.omnibase-infra.quarantine.v1`` instead of the legacy skip-and-drop path.

Eligibility (``should_replay``) is unchanged from the legacy implementation —
it is not reimplemented; it is moved.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from uuid import UUID, uuid4

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition
from aiokafka.admin import AIOKafkaAdminClient
from aiokafka.errors import KafkaConnectionError, KafkaError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from omnibase_infra.enums import EnumDlqFailureClass, EnumNonRetryableErrorCategory
from omnibase_infra.errors import DlqTopicFixedPointError
from omnibase_infra.event_bus.kafka_auth import build_aiokafka_auth_kwargs_from_env
from omnibase_infra.event_bus.mixin_kafka_dlq import DLQ_UNREADABLE_VALUE_MARKER
from omnibase_infra.event_bus.topic_constants import build_dlq_topic, is_dlq_topic
from omnibase_infra.models.event_bus.model_dlq_replay_headers import (
    REPLAY_TARGET_GROUP_HEADER,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.enum_dlq_replay_filter_type import (
    EnumDlqReplayFilterType,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_dlq_message import (
    ModelDlqMessage,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_dlq_target_replay_bound import (
    ModelDlqTargetReplayBound,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_gateway_quarantined_dlq_record import (
    ModelGatewayQuarantinedDlqRecord,
)
from omnibase_infra.nodes.node_dlq_replay_effect.models.model_unparseable_dlq_record import (
    DlqDrainRecord,
    DlqRecordUnparseableError,
    ModelUnparseableDlqRecord,
)
from omnibase_infra.nodes.node_dlq_replay_effect.replay_policy import (
    load_replay_policy,
)
from omnibase_infra.topics.topic_namespace import apply_topic_namespace
from omnibase_infra.utils.util_datetime import is_timezone_aware

logger = logging.getLogger(__name__)

# Centralized non-retryable error types (consistent with event_bus_kafka.py).
NON_RETRYABLE_ERRORS = EnumNonRetryableErrorCategory.get_all_values()

# Consumer-group identity for the persistent replay consumer. The runtime kernel
# reads ONEX_GROUP_ID (service_kernel.py:639); this default documents the value
# the dlq-replay-consumer service must set. Replaces the legacy ephemeral
# "dlq-replay-{pid}" group that left no durable read position.
DLQ_REPLAY_CONSUMER_GROUP: str = "onex-dlq-replay"

# OMN-18084: how many dead-letter envelope layers ``unwrap_nested_dlq_record``
# will strip before it refuses.
#
# Each layer JSON-escapes the one below it, so a nest DOUBLES in size per layer:
# measured, a 300-byte innermost record reaches 12,736 bytes at 8 layers (the
# live .201 record was 14,939 bytes at 8) and ~10 MB at 18. ``max_request_size``
# is 10 MB, so ~18 layers is the deepest nest that can physically be produced,
# and the deepest actually observed was 9. A cap of 16 therefore sits above
# every real nest while keeping the bound cheap to exercise.
#
# The cap is a termination guarantee, not a tuning knob. Exceeding it is a
# REFUSAL, never a truncation: a record whose real original topic was not
# reached is quarantined durably rather than published somewhere approximate.
MAX_DLQ_UNWRAP_DEPTH: int = 16


def generate_replay_correlation_id() -> UUID:
    """Mint a new correlation ID for a replay/quarantine outcome."""
    return uuid4()


def parse_datetime_with_timezone(dt_string: str) -> datetime:
    """Parse an ISO-8601 string, normalising 'Z' and assuming UTC if naive."""
    normalized = dt_string.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if not is_timezone_aware(dt):
        dt = dt.replace(tzinfo=UTC)
    return dt


def safe_truncate(text: str, max_chars: int, suffix: str = "...") -> str:
    """Truncate text to max_chars (characters, not bytes) with a suffix."""
    if len(text) <= max_chars:
        return text
    suffix_len = len(suffix)
    if max_chars <= suffix_len:
        return suffix[:max_chars]
    return text[: max_chars - suffix_len] + suffix


def sanitize_bootstrap_servers(servers: str) -> str:
    """Return host:port entries safe for logging, or '[redacted]' if unexpected."""
    if "@" in servers or "://" in servers:
        return "[redacted]"
    try:
        sanitized_parts = []
        for raw in servers.split(","):
            part = raw.strip()
            if ":" in part:
                host, port = part.rsplit(":", 1)
                if port.isdigit():
                    sanitized_parts.append(f"{host}:{port}")
                else:
                    return "[redacted]"
            else:
                sanitized_parts.append(part)
        return ",".join(sanitized_parts)
    except Exception:  # noqa: BLE001 — boundary: returns degraded response
        return "[redacted]"


class ModelDlqReplayEngineConfig(BaseModel):
    """Runtime configuration for the DLQ replay engine.

    Carries the eligibility predicate inputs (mirrors the legacy
    ``ModelReplayConfig`` fields that ``should_replay`` reads) plus Kafka
    connection details. ``bootstrap_servers`` and ``consumer_group`` are
    required; there is no silent default for the broker address.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    bootstrap_servers: str = Field(..., min_length=1)
    dlq_topic: str = Field(..., min_length=1)
    quarantine_topic: str = Field(
        default_factory=lambda: build_dlq_topic("quarantine"), min_length=1
    )
    consumer_group: str = Field(default=DLQ_REPLAY_CONSUMER_GROUP, min_length=1)
    max_replay_count: int = Field(default=5, gt=0)
    rate_limit_per_second: float = Field(default=100.0, gt=0.0)
    dry_run: bool = Field(default=False)
    filter_type: EnumDlqReplayFilterType = Field(default=EnumDlqReplayFilterType.ALL)
    filter_topics: tuple[str, ...] = Field(default=())
    filter_error_types: tuple[str, ...] = Field(default=())
    filter_correlation_ids: tuple[UUID, ...] = Field(default=())
    filter_start_time: datetime | None = Field(default=None)
    filter_end_time: datetime | None = Field(default=None)
    add_replay_headers: bool = Field(default=True)
    limit: int | None = Field(default=None, gt=0)
    max_request_size: int = Field(default=10485760, gt=0)
    request_timeout_ms: int = Field(default=30000, gt=0)
    # OMN-16422: this node is auto-wired as a PER-MESSAGE trigger on the DLQ
    # topic (event_bus.subscribe_topics in contract.yaml) but HandlerDlqReplay
    # is a whole-topic batch drain. On a self-feeding DLQ (replayed messages
    # that keep failing land right back on the same topic) an unbounded run()
    # never goes idle, never commits, and starves the outer trigger consumer's
    # heartbeat. These three fields bound every invocation so it always
    # returns quickly and always makes committed progress, regardless of how
    # busy the topic is. Defaults apply to the live runtime construction
    # (service_kernel.py) with no additional plumbing required.
    max_records_per_run: int = Field(default=200, gt=0)
    max_run_duration_seconds: float = Field(default=10.0, gt=0.0)
    commit_every_n_records: int = Field(default=25, gt=0)
    # OMN-18119: how long a topic is given to produce its FIRST record before
    # the drain moves on to the next declared topic. The contract declares
    # three subscribe topics and two of them are usually empty; without a short
    # probe an empty topic would spend the run's whole remaining wall clock in
    # aiokafka's ``getone()`` and starve the topic behind it in the order.
    # Deliberately much smaller than ``max_run_duration_seconds``: this bounds
    # a NEGATIVE answer ("nothing here"), and a topic that does produce a
    # record continues under the run's shared remaining budget.
    idle_probe_seconds: float = Field(default=0.5, gt=0.0)
    # OMN-17137 (second pass): the bound that MUST hold is "a dispatch returns
    # promptly so the outer trigger consumer keeps polling", and the record
    # loop was only one segment of that dispatch. Acquiring the run mutex,
    # ``start()``-ing the consumer and, above all, ``stop()``-ing it sit
    # OUTSIDE ``max_run_duration_seconds`` and were each an unbounded await.
    # Measured on the .201 dev lane 2026-09-16: the three per-topic consumers
    # share the single ``onex-dlq-replay`` group and the handler starts and
    # stops one of them on EVERY trigger message, so the group rebalances
    # continuously (generation 227,675 eight minutes after a cold boot). A
    # ``stop()`` issued into that storm never completed -- the last DLQ line on
    # the lane is a partition revocation at 14:27:23Z with no rejoin after it
    # -- so the dispatch never returned, the outer consumer stopped polling,
    # aiokafka evicted it at ``max_poll_interval_ms``, and nothing rejoined
    # because a rejoin only happens on the next poll. This bounds each of those
    # lifecycle awaits. It is deliberately SEPARATE from the run's wall clock
    # rather than carved out of its remainder: teardown must still get a real
    # budget on a run that legitimately spent its whole clock on records.
    dependency_lifecycle_timeout_seconds: float = Field(default=15.0, gt=0.0)
    # OMN-25106: bounds ONE detached member close (``_begin_member_close``). A
    # ``stop()`` that never returns would otherwise keep its member joined, and
    # its task alive, for the life of the process. Past the bound the close is
    # abandoned half way: aiokafka stops its heartbeat only after the
    # coordination task ends, so the member can stay in the group until the
    # process ends (group_coordinator.close(), aiokafka 0.14).
    member_close_timeout_seconds: float = Field(default=30.0, gt=0.0)
    # OMN-19241: how many times one record may FAIL (neither replayed nor
    # quarantined) before the drain stops attempting its partition. A failed
    # record withholds its offset, so without a bound the next run re-reads it
    # and fails again for as long as the cause persists. At this count the
    # partition is HALTED: nothing on it is attempted again in this process, a
    # CRITICAL line names the coordinate, and every later run result carries it
    # in ``halted_partitions``. The offset is still never committed past it.
    max_record_failure_attempts: int = Field(default=5, gt=0)
    # OMN-19085: the bound on the read that decides whether a trigger has any
    # work to do (``DlqGroupBacklogProbe``). It is taken out of the run's
    # SHARED wall clock, never added to it, so OMN-17137 stays closed; a probe
    # that does not answer inside it is treated as "unknown" and the run
    # drains exactly as it did before this field existed.
    backlog_probe_timeout_seconds: float = Field(default=3.0, gt=0.0)
    # OMN-24177: a record whose original topic is a broadcast topic is never
    # replayed -- a replay returns to the shared topic, where every consumer
    # group reads and skips it, and the next tick supersedes it. And every
    # other replay carries a per-target bound: at most max_replays replays
    # per (original topic, target consumer group) in any window of
    # window_seconds, the next record for that pair quarantined instead. Both
    # values default from the node's contract.yaml replay_policy block
    # (replay_policy.load_replay_policy, fail closed), never from code.
    broadcast_topics: tuple[str, ...] = Field(
        default_factory=lambda: load_replay_policy().broadcast_topics
    )
    target_replay_bound: ModelDlqTargetReplayBound | None = Field(
        default_factory=lambda: load_replay_policy().target_replay_bound
    )

    # OMN-26316: how many times the dead letters of one dispatch-deadline
    # expiry may be replayed together (defaults from the contract's
    # replay_policy block, never from code).
    deadline_exceeded_max_replays: int = Field(
        default_factory=lambda: load_replay_policy().deadline_exceeded_max_replays,
        ge=0,
    )

    # OMN-26566: read-request topics whose dead letters are never replayed
    # (defaults from the contract's replay_policy block, never from code).
    read_request_topics: tuple[str, ...] = Field(
        default_factory=lambda: load_replay_policy().read_request_topics
    )
    read_request_max_replays: int = Field(
        default_factory=lambda: load_replay_policy().read_request_max_replays,
        ge=0,
    )

    @field_validator("bootstrap_servers")
    @classmethod
    def _bootstrap_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError(
                "bootstrap_servers cannot be empty; provide a Kafka broker address"
            )
        return stripped


def _is_boundary_failure_terminal(original_value: str) -> bool:
    """True when the DLQ'd record is itself a ``ModelBoundaryFailureTerminal``.

    Reads the SAME field ``handler_wiring._is_boundary_failure_terminal_record``
    reads — the envelope's ``payload_type`` — so the two guards on the two legs
    of the loop cannot disagree about what a terminal is.

    Anything unparseable is reported as "not a terminal": this predicate may add
    a refusal, never withdraw eligibility from a record it cannot classify.
    """
    from omnibase_infra.runtime.boundary_failure_terminal import (
        ModelBoundaryFailureTerminal,
    )

    try:
        decoded = json.loads(original_value)
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(decoded, dict):
        return False
    return decoded.get("payload_type") == ModelBoundaryFailureTerminal.__name__


def unwrap_nested_dlq_record(
    message: ModelDlqMessage,
) -> tuple[ModelDlqMessage, int]:
    """Resolve a nested dead letter down to the record it actually wraps.

    A DLQ record whose ``original_topic`` is ITSELF a dead-letter topic is a
    dead letter about a dead letter: its ``original_value`` is another DLQ
    envelope. Replaying it publishes that inner envelope back onto the topic it
    was consumed from, one layer per pass — the fourth fixed point of OMN-18084,
    and the one #3365 did not close. Measured on the .201 dev lane 2026-09-09,
    the record at offset 21685100 of ``onex.dlq.omnibase-infra.events.v1`` was
    14,939 bytes carrying SEVEN such layers around one real record on
    ``onex.evt.omniclaude.prompt-submitted.v1``; ~1.67M retained records sat at
    depth 8-9, worth order 10M further writes at the observed 34 records/s.

    Reading the nest is strictly better than refusing it. The innermost envelope
    is the record the DLQ was built to preserve, so unwrapping hands
    ``should_replay`` the real ``original_topic``, ``error_type``,
    ``retry_count`` and body, and every existing eligibility clause then applies
    to the thing that actually failed rather than to an envelope about it.

    THE OUTER DLQ COORDINATES ARE CARRIED THROUGH DELIBERATELY. The record
    physically lives at the OUTER offset on the drained topic, and
    ``HandlerDlqReplay._mark_offset`` commits ``dlq_offset + 1`` there. Adopting
    the inner envelope's own ``offset``/``partition`` — which describe the
    original topic, not this one — would rewind the replay group.

    Args:
        message: The record as read off the DLQ topic.

    Returns:
        ``(message, 0)`` unchanged — the SAME object, unparsed — when
        ``original_topic`` is not a dead-letter topic, and ``(innermost, depth)``
        otherwise, where ``depth`` is the number of layers stripped.

    Raises:
        DlqTopicFixedPointError: The nest could not be read to a real original
            topic — a layer is not JSON, is not a DLQ envelope, or the nest is
            deeper than ``MAX_DLQ_UNWRAP_DEPTH``. Callers terminalise on this;
            they must never fall through to a publish.
    """
    if not is_dlq_topic(message.original_topic):
        return (message, 0)

    current = message
    for depth in range(1, MAX_DLQ_UNWRAP_DEPTH + 1):
        try:
            decoded = json.loads(current.original_value)
        except (ValueError, UnicodeDecodeError) as exc:
            raise DlqTopicFixedPointError(
                f"Refusing a record on {message.original_topic}: its "
                f"original_topic is a dead-letter topic, so its body should be "
                f"another dead-letter envelope, but layer {depth} is not JSON "
                f"({exc}). Its real original topic cannot be established, so "
                "there is nowhere to replay it (OMN-18084).",
                original_topic=message.original_topic,
                unwrap_depth=depth,
            ) from exc
        if not isinstance(decoded, dict):
            raise DlqTopicFixedPointError(
                f"Refusing a record on {message.original_topic}: layer {depth} "
                f"of its nest decoded to {type(decoded).__name__}, not a "
                "dead-letter envelope, so its real original topic cannot be "
                "established (OMN-18084).",
                original_topic=message.original_topic,
                unwrap_depth=depth,
            )
        try:
            current = ModelDlqMessage.from_kafka_message(
                decoded,
                dlq_offset=message.dlq_offset,
                dlq_partition=message.dlq_partition,
            )
        except DlqRecordUnparseableError as exc:
            raise DlqTopicFixedPointError(
                f"Refusing a record on {message.original_topic}: layer {depth} "
                f"of its nest is not a usable dead-letter envelope ({exc}), so "
                "its real original topic cannot be established (OMN-18084).",
                original_topic=message.original_topic,
                unwrap_depth=depth,
            ) from exc
        if not is_dlq_topic(current.original_topic):
            return (current, depth)

    raise DlqTopicFixedPointError(
        f"Refusing a record on {message.original_topic}: it is still a "
        f"dead-letter envelope after {MAX_DLQ_UNWRAP_DEPTH} layers, so its "
        "real original topic cannot be established within the unwrap bound "
        "(OMN-18084).",
        original_topic=message.original_topic,
        unwrap_depth=MAX_DLQ_UNWRAP_DEPTH,
    )


_DEADLINE_CLASS = EnumDlqFailureClass.DISPATCH_DEADLINE_EXCEEDED.value


def is_deadline_exceeded(message: ModelDlqMessage) -> bool:
    """Whether the dead letter ends a dispatch that outlived its deadline (OMN-26316)."""
    return (
        message.failure_class == _DEADLINE_CLASS
        or f"failure_class={_DEADLINE_CLASS}" in message.failure_reason
    )


def should_replay(
    message: ModelDlqMessage, config: ModelDlqReplayEngineConfig
) -> tuple[bool, str]:
    """Eligibility predicate — relocated from scripts/dlq_replay.py.

    Evaluation order: boundary failure terminal, max-retry count, non-retryable
    error type, time-range (orthogonal), then the type-specific filter. Returns
    (eligible, reason).

    THE TERMINAL CHECK COMES FIRST, AND IT IS PERMANENT (OMN-17895). Replay
    exists to re-attempt work that might succeed on a second look. A boundary
    failure terminal is not work — it is the runtime's own answer that some work
    will never be attempted again. It carries no request payload, so every
    consumer holding a dispatcher for its topic's ``event_type`` fails
    ``model_validate`` on it deterministically; attempt 2 fails exactly as
    attempt 1 did, and each attempt MULTIPLIES because every rejecting consumer
    DLQs it independently.

    Measured on the dev lane 2026-09-04: 11,328 of the 11,340 records on
    ``onex.evt.omnimarket.swarm-fanout-completed.v1`` carried
    ``x-replayed-by=node_dlq_replay_effect``. One burst bucketed by replay count
    was 12 / 24 / 48 / 96 / 192 / 384 — exact doubling per round from two
    rejecting consumers, sum 2^0..2^5 = 63x per terminal. The
    ``max_replay_count`` cap bounded it; it did not prevent it. The identical
    signature was live on ``onex.evt.omnimarket.redeploy-completed.v1`` and
    ``onex.evt.omnibase-infra.runtime-manifest-published.v1`` in the same window,
    so this is a property of the record class, not of one contract.

    Refusal here routes the record to ``quarantine_topic`` on the caller's
    existing non-replayable path (OMN-12619), so it stays durable and
    reclassifiable rather than being dropped.
    """
    # OMN-17896: the empty-body clause comes FIRST because an empty body is
    # not a record that MIGHT succeed on a second look -- it is one that is
    # guaranteed to fail in every consumer of the original topic. Publishing
    # it produced ~4 zero-byte records/s on the dev lane and 5,535 decode
    # errors per five minutes, and no other clause in this predicate would
    # ever have stopped it.
    if not message.original_value.strip():
        return (
            False,
            "Empty original body: the DLQ record carries no original message "
            "body, so replaying it would publish a zero-byte record that no "
            "consumer of the original topic can decode (OMN-17896)",
        )

    if message.redacted_fields:
        return (
            False,
            "Redacted original body: the dead-letter publisher removed "
            f"{len(message.redacted_fields)} credential-named field(s) "
            f"({', '.join(sorted(message.redacted_fields))}) from this "
            "record's body (OMN-18385), so the body is deliberately "
            "incomplete. Republishing it would put a command carrying a "
            "redaction marker where its credential belongs onto the original "
            "topic, which cannot authenticate and would dead-letter again. "
            "The credential is gone by design and cannot be restored from "
            "this record; the producer must re-issue the command",
        )

    if message.original_value == DLQ_UNREADABLE_VALUE_MARKER:
        return (
            False,
            "Unreadable original body: the DLQ record records that the "
            f"original value could not be read ({DLQ_UNREADABLE_VALUE_MARKER}); "
            "those marker bytes are a statement, not a body, and must not be "
            "published to the original topic (OMN-17896)",
        )

    # OMN-18084: a record whose original topic is ITSELF a dead-letter topic
    # cannot be replayed anywhere -- publishing to ``original_topic`` writes it
    # back onto the sink it was consumed from. ``HandlerDlqReplay`` unwraps the
    # nest before it gets here, so in the wired path this clause is reached only
    # by a caller that does NOT unwrap (``scripts/dlq_replay.py``). It is an
    # ELIGIBILITY refusal rather than only the producer's raise on purpose: a
    # refusal here routes the record to the durable quarantine topic and the
    # offset advances, whereas a raise inside ``replay_message`` is recorded
    # FAILED, which blocks the partition and redelivers the record forever.
    if is_dlq_topic(message.original_topic):
        return (
            False,
            "Dead-letter original topic: the record's original_topic "
            f"{message.original_topic} is itself a dead-letter topic, so "
            "replaying it would write the record back onto the sink it was "
            "consumed from — the loop that ran at 34 records/s on the .201 dev "
            "lane after the first three fixed points were closed (OMN-18084)",
        )

    if message.original_topic in config.broadcast_topics:
        return (
            False,
            f"Broadcast topic: {message.original_topic} is declared in the "
            "replay policy as a topic every consumer group reads, so a replay "
            "would re-send the record to all of them and the next one "
            "supersedes it; the record is quarantined, not replayed "
            "(OMN-24177)",
        )

    if _is_boundary_failure_terminal(message.original_value):
        return (
            False,
            "Boundary failure terminal: the record is an answer, not a request — "
            "replaying it is deterministically undispatchable and amplifies once "
            "per rejecting consumer (OMN-17895)",
        )

    if message.retry_count >= config.max_replay_count:
        return (
            False,
            f"Exceeded max replay count: {message.retry_count} >= {config.max_replay_count}",
        )

    if message.error_type in NON_RETRYABLE_ERRORS:
        return (False, f"Non-retryable error type: {message.error_type}")

    # OMN-21324: the consume boundary DLQs under the wrapper's class name, so
    # the cause is only in the message. Without this clause a refused command
    # was replayed five times and terminalized six times.
    if EnumNonRetryableErrorCategory.is_non_retryable_text(message.failure_reason):
        return (
            False,
            f"Non-retryable error type in failure reason: {message.error_type}",
        )

    if _is_boundary_failure_terminal(message.original_value):
        return (
            False,
            "Boundary failure terminal: the record is an answer, not a request — "
            "replaying it is deterministically undispatchable and amplifies once "
            "per rejecting consumer (OMN-17895)",
        )

    if message.retry_count >= config.max_replay_count:
        return (
            False,
            f"Exceeded max replay count: {message.retry_count} >= {config.max_replay_count}",
        )

    if message.error_type in NON_RETRYABLE_ERRORS:
        return (False, f"Non-retryable error type: {message.error_type}")

    # OMN-21324: the consume boundary DLQs under the wrapper's class name, so
    # the cause is only in the message. Without this clause a refused command
    # was replayed five times and terminalized six times.
    if EnumNonRetryableErrorCategory.is_non_retryable_text(message.failure_reason):
        return (
            False,
            f"Non-retryable error type in failure reason: {message.error_type}",
        )

    if (
        message.original_topic in config.read_request_topics
        and message.retry_count >= config.read_request_max_replays
    ):
        return (
            False,
            f"Read request: {message.original_topic} is declared in the replay "
            "policy as an idempotent read its requester retries; a replay of a "
            "failed read is another slow read on the runtime loop that writes a "
            f"fresh dead letter. {message.retry_count} replays seen, at most "
            f"{config.read_request_max_replays} allowed for the lineage "
            "(OMN-26566)",
        )

    # OMN-25856: a command its publisher malformed fails ``model_validate`` on
    # every replay, so replay only multiplies the failed terminal. Measured on
    # the dev lane (24 h to 2026-11-24T17:28Z): 935 of 935 delegate-skill dead
    # letters were this class and 640 extra failed events came from replaying
    # them to ``max_replay_count``. The class is read from the envelope's own
    # ``failure_class`` key, and from the reason text for a record that carries
    # only the marker. Quarantined with this reason, never replayed.
    in_flight = EnumDlqFailureClass.IN_FLIGHT_DELIVERY_EXHAUSTED.value
    if (
        message.failure_class == in_flight
        or f"failure_class={in_flight}" in message.failure_reason
    ):
        return (
            False,
            f"Reader-killing record: failure_class={in_flight}, a replay would "
            "end its consumer process again (OMN-19260)",
        )

    declined = EnumDlqFailureClass.REDELIVERY_DECLINED.value
    if (
        message.failure_class == declined
        or f"failure_class={declined}" in message.failure_reason
    ):
        return (
            False,
            f"Redelivery declined: failure_class={declined}, the node's contract "
            "says a second run repeats an outside write, and a replay is a second "
            "run (OMN-19260)",
        )

    exhausted = EnumDlqFailureClass.FAILED_DELIVERY_EXHAUSTED.value
    if (
        message.failure_class == exhausted
        or f"failure_class={exhausted}" in message.failure_reason
    ):
        return (
            False,
            f"Delivery limit spent: failure_class={exhausted}, a replay starts "
            "the count again, so the limit would bound nothing (OMN-19260)",
        )

    publisher_malformed = EnumDlqFailureClass.PUBLISHER_MALFORMED.value
    if (
        message.failure_class == publisher_malformed
        or f"failure_class={publisher_malformed}" in message.failure_reason
    ):
        return (
            False,
            f"Publisher-malformed command: failure_class={publisher_malformed}, "
            "the payload fails model_validate for every type-scoped candidate, "
            "so a replay meets the same validator and ends in another failed "
            "terminal; the publisher must re-issue it (OMN-25856)",
        )

    if is_deadline_exceeded(message) and (
        message.retry_count >= config.deadline_exceeded_max_replays
    ):
        return (
            False,
            f"Dispatch deadline exceeded: failure_class={_DEADLINE_CLASS}, the "
            "handler that outlived its deadline is still running abandoned, so "
            "a replay adds another orphan dispatch instead of retrying; "
            f"{message.retry_count} replays seen, at most "
            f"{config.deadline_exceeded_max_replays} allowed for the lineage "
            "(OMN-26316)",
        )

    if config.filter_start_time or config.filter_end_time:
        try:
            failure_dt = parse_datetime_with_timezone(message.failure_timestamp)
            if config.filter_start_time and failure_dt < config.filter_start_time:
                return (False, f"Before start time: {config.filter_start_time}")
            if config.filter_end_time and failure_dt > config.filter_end_time:
                return (False, f"After end time: {config.filter_end_time}")
        except ValueError as exc:
            logger.warning(
                "Failed to parse failure_timestamp, skipping time filter",
                extra={
                    "correlation_id": str(message.correlation_id),
                    "failure_timestamp": message.failure_timestamp,
                    "parse_error": str(exc),
                },
            )

    if config.filter_type == EnumDlqReplayFilterType.BY_TOPIC:
        if message.original_topic not in config.filter_topics:
            return (False, f"Topic not in filter: {message.original_topic}")
    elif config.filter_type == EnumDlqReplayFilterType.BY_ERROR_TYPE:
        if message.error_type not in config.filter_error_types:
            return (False, f"Error type not in filter: {message.error_type}")
    elif config.filter_type == EnumDlqReplayFilterType.BY_CORRELATION_ID:
        if message.correlation_id not in config.filter_correlation_ids:
            return (False, f"Correlation ID not in filter: {message.correlation_id}")
    elif config.filter_type == EnumDlqReplayFilterType.BY_TIME_RANGE:
        # Time windows are applied orthogonally above; this branch makes the
        # time-range-only filter explicit in logs and future maintenance.
        return (True, "Eligible for replay within time range")

    return (True, "Eligible for replay")


_MEMBER_CLOSES: set[asyncio.Task[None]] = set()
"""Closes in flight. The event loop holds only a weak reference to a task, so
each one is kept here until it finishes (OMN-25106)."""


async def _close_member(consumer: AIOKafkaConsumer, timeout_seconds: float) -> None:
    try:
        await asyncio.wait_for(consumer.stop(), timeout=timeout_seconds)
    except TimeoutError:
        logger.warning(
            "DLQ consumer close did not finish within %.1fs and was abandoned; "
            "aiokafka stops the heartbeat only after the coordination task "
            "ends, so the member can stay in the group until this process ends",
            timeout_seconds,
        )
    except KafkaError as exc:
        logger.warning("Error stopping DLQ consumer: %s", exc)
    except asyncio.CancelledError:
        # aiokafka's close can raise CancelledError from a task it has just
        # cancelled itself (see ``_stop_group_less_reader``); that is not a
        # cancellation of this task, so it is absorbed, a real one is not.
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        logger.debug("DLQ consumer close raised aiokafka's close-race CancelledError")


def _member_close_finished(task: asyncio.Task[None]) -> None:
    """Forget a finished close, and say so when it ended any way but cleanly.

    Reading the exception here is also what retrieves it: a close that failed
    with anything but a ``KafkaError`` on the start-failure path, where nothing
    awaits the task, would otherwise end as an unretrieved task exception that
    only the interpreter reports, at garbage collection (OMN-25106).
    """
    _MEMBER_CLOSES.discard(task)
    if task.cancelled():
        logger.warning("DLQ consumer close was cancelled before it finished")
        return
    exc = task.exception()
    if exc is not None:
        logger.error("DLQ consumer close failed", exc_info=exc)


def _begin_member_close(
    consumer: AIOKafkaConsumer, timeout_seconds: float
) -> asyncio.Task[None]:
    """Start closing one group member as a task of its own (OMN-25106).

    The task is not a child of the caller, so a ``wait_for`` timeout or a
    cancelled dispatch that stops waiting for it does not abort the close:
    the member leaves the group, which is the only thing that frees its
    partition assignment. Nothing here awaits, so it is safe on the path of
    a cancellation.
    """
    task = asyncio.ensure_future(_close_member(consumer, timeout_seconds))
    _MEMBER_CLOSES.add(task)
    task.add_done_callback(_member_close_finished)
    return task


class DLQConsumer:
    """Reads and parses messages from a DLQ topic with a persistent group.

    OMN-27462: a group member is kept joined between runs. ``start()`` is a join
    of the shared ``onex-dlq-replay`` group and ``stop()`` a leave, and every DLQ
    record triggers a run, so a start/stop per run rebalanced the group about ten
    times a minute while a topic held a backlog. The handler starts a stopped
    member and never stops one that has this flag set.
    """

    keeps_group_membership = True

    def __init__(self, config: ModelDlqReplayEngineConfig) -> None:
        self.config = config
        self._consumer: AIOKafkaConsumer | None = None
        self._started = False

    async def start(self) -> None:
        logger.info(
            "Starting DLQ consumer for topic: %s",
            self.config.dlq_topic,
            extra={
                "bootstrap_servers": sanitize_bootstrap_servers(
                    self.config.bootstrap_servers
                ),
                "consumer_group": self.config.consumer_group,
            },
        )
        if self._consumer is not None:
            # A member this object still holds is one an earlier start() or
            # stop() did not finish with; overwriting the reference would
            # leave it in the group with nothing able to stop it (OMN-25106).
            _begin_member_close(
                self._consumer, self.config.member_close_timeout_seconds
            )
            self._consumer = None
            self._started = False
        consumer = AIOKafkaConsumer(
            apply_topic_namespace(self.config.dlq_topic),
            bootstrap_servers=self.config.bootstrap_servers,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
            group_id=self.config.consumer_group,
            # OMN-17137: this is NOT an idle-iteration timeout. In aiokafka
            # ``consumer_timeout_ms`` is the background fetching routine's
            # max wait (default 200ms) -- ``__anext__`` still blocks forever
            # on a quiet topic. Nothing below ``HandlerDlqReplay.run()``
            # bounds the wait for the next record; run() owns that bound.
            consumer_timeout_ms=5000,
            **build_aiokafka_auth_kwargs_from_env(),
        )
        self._consumer = consumer
        try:
            await consumer.start()
        except BaseException as exc:
            # OMN-25106: ``consumer.start()`` JOINS the shared group, and the
            # handler bounds it with ``asyncio.wait_for``, so a timeout cancels
            # it half way. The member has a seat and a running heartbeat from
            # that point, but ``_started`` is still False and ``stop()`` only
            # acts when it is True: before this the reference was overwritten
            # by the next start() and the member stayed in the group, holding
            # its partition assignment, until the process ended. Every failure
            # path, a cancellation included, ends the member it began.
            self._consumer = None
            _begin_member_close(consumer, self.config.member_close_timeout_seconds)
            if isinstance(exc, KafkaConnectionError):
                logger.exception("Failed to connect DLQ consumer to Kafka")
            elif isinstance(exc, KafkaError):
                logger.exception("Kafka error during DLQ consumer start")
            raise
        self._started = True

    async def stop(self) -> None:
        # The reference is dropped FIRST and the close runs as its own task:
        # the handler bounds this call with ``asyncio.wait_for``, and a
        # cancellation that reached aiokafka's close half way left a member in
        # the group that nothing could stop again (OMN-25106). The shield lets
        # the caller stop waiting while the close still finishes.
        consumer, self._consumer = self._consumer, None
        self._started = False
        if consumer is not None:
            await asyncio.shield(
                _begin_member_close(consumer, self.config.member_close_timeout_seconds)
            )

    async def commit_offsets(self, offsets: Mapping[tuple[str, int], int]) -> None:
        """Commit an EXPLICIT offset map built from completed records only.

        ``offsets`` maps ``(topic, partition)`` to the next offset to read —
        i.e. one past the last record whose handling completed. Committing this
        rather than the position is what makes a deadline, a cancellation or a
        failed quarantine publish a REDELIVERY rather than a silent loss
        (OMN-17896; §4 must-not item 18 of the lab repair plan).
        """
        if not offsets:
            return
        if self._started and self._consumer is not None:
            await self._consumer.commit(
                {
                    # The ledger keys the CANONICAL topic (it is copied from
                    # the configured dlq_topic); a commit coordinate must be
                    # PHYSICAL (OMN-18891).
                    TopicPartition(apply_topic_namespace(topic), partition): next_offset
                    for (topic, partition), next_offset in offsets.items()
                }
            )

    async def consume_messages(self) -> AsyncIterator[DlqDrainRecord]:
        """Yield each DLQ record, parsed — or, when it cannot be parsed, as a
        typed ``ModelUnparseableDlqRecord`` carrying its raw bytes. Gateway
        forensic records yield ``ModelGatewayQuarantinedDlqRecord`` instead:
        they are already durably quarantined (OMN-20318).

        OMN-17896. This generator performs NO durable write, deliberately. It
        is driven through ``asyncio.wait_for(anext(...), timeout=remaining)``
        in ``HandlerDlqReplay.run()``, so anything awaited here is inside that
        timeout: a deadline landing mid-publish would CANCEL the publish, the
        handler would catch ``TimeoutError`` as the ordinary idle-topic case,
        break, and commit — losing the very record the publish was meant to
        make durable. So the refusal is carried out as a VALUE and the handler
        quarantines it on its own frame.

        Nothing is skipped. The two bare ``continue`` statements that used to
        drop a null-valued record and an undecodable-JSON record are gone: the
        consumer's position has already advanced past both by the time this
        body runs, so a skip here is a record the trailing commit erases.
        """
        if not self._started or self._consumer is None:
            raise RuntimeError("Consumer not started")
        try:
            async for msg in self._consumer:
                if msg.value is None:
                    logger.warning("Null DLQ message value at offset %s", msg.offset)
                    yield ModelUnparseableDlqRecord(
                        dlq_topic=self.config.dlq_topic,
                        dlq_partition=msg.partition,
                        dlq_offset=msg.offset,
                        raw_value=None,
                        reason=(
                            "DLQ record carries a null value, so no original "
                            "message can be established from it"
                        ),
                    )
                    continue
                try:
                    decoded_value = msg.value.decode("utf-8")
                except UnicodeDecodeError:
                    decoded_value = msg.value.decode("utf-8", errors="replace")
                try:
                    payload = json.loads(decoded_value)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Failed to parse DLQ message at offset %s: %s", msg.offset, exc
                    )
                    yield ModelUnparseableDlqRecord(
                        dlq_topic=self.config.dlq_topic,
                        dlq_partition=msg.partition,
                        dlq_offset=msg.offset,
                        raw_value=msg.value,
                        reason=f"DLQ record body is not JSON: {exc}",
                    )
                    continue
                gateway_record = ModelGatewayQuarantinedDlqRecord.from_payload(
                    payload,
                    dlq_topic=self.config.dlq_topic,
                    dlq_partition=msg.partition,
                    dlq_offset=msg.offset,
                )
                if gateway_record is not None:
                    logger.info(
                        "Gateway record at %s/%s/%s is already quarantined (%s)",
                        gateway_record.dlq_topic,
                        gateway_record.dlq_partition,
                        gateway_record.dlq_offset,
                        gateway_record.failure_class,
                    )
                    yield gateway_record
                    continue
                try:
                    parsed = ModelDlqMessage.from_kafka_message(
                        payload=payload,
                        dlq_offset=msg.offset,
                        dlq_partition=msg.partition,
                    )
                except (DlqRecordUnparseableError, ValidationError) as exc:
                    # ONLY these two typed refusals. Never a bare
                    # ``except Exception``: that would swallow programming
                    # errors into the quarantine path and hide them.
                    logger.warning(
                        "Refusing unparseable DLQ record at offset %s: %s",
                        msg.offset,
                        exc,
                    )
                    yield ModelUnparseableDlqRecord(
                        dlq_topic=self.config.dlq_topic,
                        dlq_partition=msg.partition,
                        dlq_offset=msg.offset,
                        raw_value=msg.value,
                        reason=f"DLQ record could not be parsed: {exc}",
                    )
                    continue
                yield parsed
        except asyncio.CancelledError:
            logger.info("DLQ consumption cancelled")
            raise
        except KafkaError:
            logger.exception("Kafka error during DLQ consumption")
            raise


async def _stop_group_less_reader(reader: AIOKafkaConsumer) -> None:
    """Stop a group-less consumer without leaking aiokafka's close race.

    Measured on the .201 dev lane 2026-09-24 (aiokafka 0.13.0): ``stop()``
    called soon after ``start()`` on a consumer with ``group_id=None`` raises
    ``CancelledError`` out of the no-group coordinator's ``close()``, which
    awaits a task it has just cancelled. That is not a cancellation of the
    caller, so it is absorbed here; a REAL cancellation of the calling task
    (``cancelling()`` is non-zero, e.g. the handler's probe timeout firing) is
    re-raised untouched.
    """
    try:
        await reader.stop()
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        logger.debug(
            "group-less reader close raised aiokafka's close-race CancelledError"
        )


class DlqGroupBacklogProbe:
    """How many records the replay group has NOT committed, per topic (OMN-19085).

    WHY THIS EXISTS. ``node_dlq_replay_effect`` is auto-wired as a PER-RECORD
    trigger on every DLQ topic it drains, and every trigger ran a full drain:
    ``DLQConsumer.start()`` for each declared topic in turn, which JOINS the
    shared ``onex-dlq-replay`` group. A join into an Empty group waits the
    broker's ``group_initial_rebalance_delay`` (3000 ms on redpanda), so a
    trigger cost about 10 s even when every topic was already fully drained.
    Measured on the .201 dev lane 2026-09-24: the replay group's lag was 0 on
    all three topics while the events-topic TRIGGER group sat 44,178 records
    behind (the stale triggers of the OMN-19241 replay storm), draining at
    about six a minute. Its committed offset moved once per fetched batch of
    about 69 records, i.e. every ~11.5 minutes, so the broker readiness probe
    (OMN-18789, 300 s window) read ``group_not_synced`` continuously.

    WHAT IT READS, AND WHY IT NEVER JOINS. Committed offsets come from the
    group coordinator through an admin client (OffsetFetch), and log-start and
    log-end offsets from a GROUP-LESS consumer (ListOffsets). Neither is a
    group member, so reading the backlog cannot rebalance the group it
    measures. ``undrained = end - max(committed, log_start)``; a partition with
    no commit counts from log start, which is where ``auto_offset_reset=
    earliest`` would begin.

    The committed offsets are read BEFORE the log-end offsets, so a record
    appended between the two reads can only make the answer larger, never
    smaller.

    WHY A ZERO IS SAFE TO ACT ON. The replay group commits only records whose
    handling COMPLETED (OMN-17896 explicit offset map). A trigger is itself a
    record on the topic it triggers, appended before it could be delivered, so
    a read taken while handling that trigger that finds the topic's undrained
    count at 0 proves the trigger's own record -- and everything before it --
    was already replayed or quarantined. A read that fails, times out or omits
    a topic proves nothing, and the caller then drains as before.

    Raises whatever the Kafka clients raise; the handler owns the fallback.
    """

    def __init__(self, config: ModelDlqReplayEngineConfig) -> None:
        self.config = config

    async def undrained(self, topics: Sequence[str]) -> dict[str, int]:
        """Return ``{canonical_topic: undrained_record_count}`` for ``topics``.

        A topic the broker does not report partitions for is omitted rather
        than reported as 0: an absent answer must never read as "drained".
        """
        auth = build_aiokafka_auth_kwargs_from_env()
        physical_to_canonical = {apply_topic_namespace(t): t for t in topics}
        admin = AIOKafkaAdminClient(
            bootstrap_servers=self.config.bootstrap_servers,
            request_timeout_ms=self.config.request_timeout_ms,
            **auth,
        )
        try:
            await admin.start()
            # Partitions come from the admin client's own metadata request. A
            # freshly started consumer that has subscribed to nothing answers
            # ``partitions_for_topic`` with None (measured live on the .201 dev
            # lane), which would make every topic look unknown.
            described = await admin.describe_topics(list(physical_to_canonical))
            partitions = [
                TopicPartition(str(entry["topic"]), int(part["partition"]))
                for entry in described
                if entry.get("error_code") == 0
                and entry.get("topic") in physical_to_canonical
                for part in entry.get("partitions", [])
            ]
            if not partitions:
                return {}
            committed = await admin.list_consumer_group_offsets(
                self.config.consumer_group, partitions=partitions
            )
        finally:
            await admin.close()

        reader = AIOKafkaConsumer(
            bootstrap_servers=self.config.bootstrap_servers,
            group_id=None,
            enable_auto_commit=False,
            request_timeout_ms=self.config.request_timeout_ms,
            **auth,
        )
        try:
            await reader.start()
            end = await reader.end_offsets(partitions)
            start = await reader.beginning_offsets(partitions)
        finally:
            await _stop_group_less_reader(reader)

        undrained: dict[str, int] = {}
        for tp in partitions:
            meta = committed.get(tp)
            done = meta.offset if meta is not None and meta.offset >= 0 else -1
            position = max(done, start[tp])
            canonical = physical_to_canonical[tp.topic]
            undrained[canonical] = undrained.get(canonical, 0) + max(
                end[tp] - position, 0
            )
        return undrained


class DLQProducer:
    """Replays messages back to their original topic with replay headers."""

    def __init__(self, config: ModelDlqReplayEngineConfig) -> None:
        self.config = config
        self._producer: AIOKafkaProducer | None = None
        self._started = False
        self._last_publish: datetime | None = None
        self._interval = 1.0 / config.rate_limit_per_second

    async def start(self) -> None:
        try:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.config.bootstrap_servers,
                acks="all",
                enable_idempotence=True,
                max_request_size=self.config.max_request_size,
                request_timeout_ms=self.config.request_timeout_ms,
                **build_aiokafka_auth_kwargs_from_env(),
            )
            await self._producer.start()
            self._started = True
        except KafkaConnectionError:
            logger.exception("Failed to connect DLQ producer to Kafka")
            raise
        except KafkaError:
            logger.exception("Kafka error during DLQ producer start")
            raise

    async def stop(self) -> None:
        if self._started and self._producer is not None:
            try:
                await self._producer.stop()
            except KafkaError as exc:
                logger.warning("Error stopping DLQ producer: %s", exc)
            finally:
                self._started = False
                self._producer = None

    async def replay_message(
        self, message: ModelDlqMessage, replay_correlation_id: UUID
    ) -> None:
        """Replay a message to its original topic. Raises on publish failure."""
        if not self._started or self._producer is None:
            raise RuntimeError("Producer not started")

        # OMN-18084: last-resort refusal, checked BEFORE the rate limiter so a
        # refusal never sleeps. This producer's destination is whatever the
        # record names, and until now nothing in this file consulted
        # ``is_dlq_topic`` at all -- a record whose ``original_topic`` was
        # ``onex.dlq.omnibase-infra.events.v1`` was published straight back onto
        # it. ``should_replay`` and ``unwrap_nested_dlq_record`` mean the wired
        # path never reaches this raise; it is here so that no future caller can
        # publish onto a dead-letter sink through this producer without saying
        # so out loud, exactly as the zero-byte refusal below does for a body.
        if is_dlq_topic(message.original_topic):
            raise DlqTopicFixedPointError(
                "Refusing to replay onto a dead-letter topic: "
                f"{message.original_topic} is the sink this record was consumed "
                "from, so publishing there re-dead-letters it rather than "
                "re-attempting it. Unwrap the nested envelope to its innermost "
                "real original topic, or terminalise the record (OMN-18084).",
                original_topic=message.original_topic,
            )

        if self._last_publish is not None:
            elapsed = (datetime.now(UTC) - self._last_publish).total_seconds()
            if elapsed < self._interval:
                await asyncio.sleep(self._interval - elapsed)

        headers: list[tuple[str, bytes]] = []
        if self.config.add_replay_headers:
            headers = [
                ("x-replay-count", str(message.retry_count + 1).encode("utf-8")),
                ("x-replayed-at", datetime.now(UTC).isoformat().encode("utf-8")),
                ("x-replayed-by", b"node_dlq_replay_effect"),
                ("x-original-dlq-offset", str(message.dlq_offset).encode("utf-8")),
                ("x-replay-correlation-id", str(replay_correlation_id).encode("utf-8")),
                ("correlation_id", str(message.correlation_id).encode("utf-8")),
            ]
            if message.original_message_id is not None:
                headers.append(
                    ("message_id", str(message.original_message_id).encode("utf-8"))
                )
            # OMN-22822: return the record to the subscriber that failed it,
            # not to every subscriber of the topic. A dead letter that does
            # not name a group (written before the publisher recorded it)
            # carries no target and replays to everyone, as before.
            if message.consumer_group is not None:
                headers.append(
                    (
                        REPLAY_TARGET_GROUP_HEADER,
                        message.consumer_group.encode("utf-8"),
                    )
                )

        # OMN-17896: last-resort refusal. ``should_replay`` already refuses an
        # empty or unreadable body, so this is unreachable in the wired path --
        # it is here so that no future caller can publish a zero-byte record
        # through this producer without saying so out loud.
        if not message.original_value.strip():
            raise DlqRecordUnparseableError(
                "Refusing to replay a record with no original body: encoding it "
                "would publish a zero-byte record onto "
                f"{message.original_topic} that no consumer can decode "
                "(OMN-17896)"
            )

        key = (
            message.original_key.encode("utf-8", errors="replace")
            if message.original_key
            else None
        )
        value = message.original_value.encode("utf-8", errors="replace")

        # Replay lands back on the ORIGINAL topic, in this lane's namespace
        # rather than the shared one (OMN-18891).
        await self._producer.send_and_wait(
            apply_topic_namespace(message.original_topic),
            value=value,
            key=key,
            headers=headers,
        )
        self._last_publish = datetime.now(UTC)


class DLQQuarantineProducer:
    """Publishes non-replayable messages to onex.dlq.omnibase-infra.quarantine.v1 (OMN-12619).

    This is the durable replacement for the legacy skip-and-drop path. A
    non-replayable message is wrapped with the quarantine decision (reason,
    original DLQ coordinates, and a quarantine correlation ID) and published so
    a quarantine owner can later reclassify or re-enter it. Publish failures
    propagate so the caller never records a false QUARANTINED success.
    """

    def __init__(self, config: ModelDlqReplayEngineConfig) -> None:
        self.config = config
        self._producer: AIOKafkaProducer | None = None
        self._started = False

    async def start(self) -> None:
        try:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.config.bootstrap_servers,
                acks="all",
                enable_idempotence=True,
                max_request_size=self.config.max_request_size,
                request_timeout_ms=self.config.request_timeout_ms,
                **build_aiokafka_auth_kwargs_from_env(),
            )
            await self._producer.start()
            self._started = True
        except KafkaError:
            logger.exception("Kafka error during quarantine producer start")
            raise

    async def stop(self) -> None:
        if self._started and self._producer is not None:
            try:
                await self._producer.stop()
            except KafkaError as exc:
                logger.warning("Error stopping quarantine producer: %s", exc)
            finally:
                self._started = False
                self._producer = None

    @staticmethod
    def build_quarantine_payload(
        message: ModelDlqMessage,
        reason: str,
        quarantine_correlation_id: UUID,
        source_dlq_topic: str,
    ) -> dict[str, object]:
        """Build the durable quarantine record payload for a PARSED message."""
        return {
            "quarantine_class": "parsed_dlq_record",
            "quarantine_correlation_id": str(quarantine_correlation_id),
            "quarantined_at": datetime.now(UTC).isoformat(),
            "quarantined_by": "node_dlq_replay_effect",
            "reason": reason,
            "original_topic": message.original_topic,
            "original_correlation_id": str(message.correlation_id),
            "error_type": message.error_type,
            "retry_count": message.retry_count,
            "source_dlq_topic": source_dlq_topic,
            "source_dlq_offset": message.dlq_offset,
            "source_dlq_partition": message.dlq_partition,
            "original_payload": message.raw_payload,
        }

    @staticmethod
    def build_unparseable_quarantine_payload(
        record: ModelUnparseableDlqRecord,
        quarantine_correlation_id: UUID,
    ) -> dict[str, object]:
        """Build the durable quarantine payload for a record that would not parse.

        OMN-17896. ``build_quarantine_payload`` reads ``original_topic``,
        ``correlation_id``, ``error_type``, ``retry_count`` and ``raw_payload``
        off a constructed ``ModelDlqMessage`` — the exact object whose
        construction just failed — so it cannot express this record, and
        inventing those five values would be the fabricated default this whole
        change exists to remove. The bytes are carried base64-encoded because
        they are, by definition, not known to be text; the encoding is named in
        the record rather than assumed. ``quarantine_class`` keeps this
        distinguishable from a parsed quarantine so a later reclassifier can
        tell "this could not be parsed" from "this was parsed and refused".
        """
        raw = record.raw_value
        return {
            "quarantine_class": "unparseable_dlq_record",
            "quarantine_correlation_id": str(quarantine_correlation_id),
            "quarantined_at": datetime.now(UTC).isoformat(),
            "quarantined_by": "node_dlq_replay_effect",
            "reason": record.reason,
            "source_dlq_topic": record.dlq_topic,
            "source_dlq_offset": record.dlq_offset,
            "source_dlq_partition": record.dlq_partition,
            "original_raw_value_encoding": "base64",
            "original_raw_value_b64": (
                None if raw is None else base64.b64encode(raw).decode("ascii")
            ),
            "original_raw_value_bytes": None if raw is None else len(raw),
        }

    async def quarantine_message(
        self,
        message: ModelDlqMessage,
        reason: str,
        quarantine_correlation_id: UUID,
    ) -> object:
        """Publish a non-replayable message to the quarantine topic.

        Raises on publish failure; the caller must NOT record QUARANTINED
        success unless this returns normally. Returns the broker's own record
        metadata — the CONFIRMATION of publication — so the caller binds a
        durability fact rather than the mere absence of an exception.
        """
        if not self._started or self._producer is None:
            raise RuntimeError("Quarantine producer not started")

        payload = self.build_quarantine_payload(
            message, reason, quarantine_correlation_id, self.config.dlq_topic
        )
        headers: list[tuple[str, bytes]] = [
            ("x-quarantine-reason", reason.encode("utf-8")),
            (
                "x-quarantine-correlation-id",
                str(quarantine_correlation_id).encode("utf-8"),
            ),
            ("correlation_id", str(message.correlation_id).encode("utf-8")),
        ]
        key = str(message.correlation_id).encode("utf-8")
        value = json.dumps(payload).encode("utf-8")
        return await self._producer.send_and_wait(
            apply_topic_namespace(self.config.quarantine_topic),
            value=value,
            key=key,
            headers=headers,
        )

    async def quarantine_unparseable_record(
        self,
        record: ModelUnparseableDlqRecord,
        quarantine_correlation_id: UUID,
    ) -> object:
        """Publish an UNPARSEABLE DLQ record, raw bytes intact (OMN-17896).

        Raises on publish failure. Returns the broker's record metadata so the
        caller can bind the confirmation before advancing any offset.
        """
        if not self._started or self._producer is None:
            raise RuntimeError("Quarantine producer not started")

        payload = self.build_unparseable_quarantine_payload(
            record, quarantine_correlation_id
        )
        headers: list[tuple[str, bytes]] = [
            ("x-quarantine-reason", record.reason.encode("utf-8")),
            (
                "x-quarantine-correlation-id",
                str(quarantine_correlation_id).encode("utf-8"),
            ),
            ("x-quarantine-class", b"unparseable_dlq_record"),
        ]
        # No correlation id exists for a record that would not parse, so the
        # key is its DLQ coordinate — deterministic, and never invented.
        key = (
            f"{record.dlq_topic}:{record.dlq_partition}:{record.dlq_offset}"
        ).encode()
        value = json.dumps(payload).encode("utf-8")
        return await self._producer.send_and_wait(
            apply_topic_namespace(self.config.quarantine_topic),
            value=value,
            key=key,
            headers=headers,
        )


__all__ = [
    "DLQ_REPLAY_CONSUMER_GROUP",
    "DLQ_UNREADABLE_VALUE_MARKER",
    "MAX_DLQ_UNWRAP_DEPTH",
    "DLQConsumer",
    "DLQProducer",
    "DLQQuarantineProducer",
    "DlqGroupBacklogProbe",
    "ModelDlqReplayEngineConfig",
    "ModelDlqTargetReplayBound",
    "generate_replay_correlation_id",
    "parse_datetime_with_timezone",
    "safe_truncate",
    "sanitize_bootstrap_servers",
    "should_replay",
    "unwrap_nested_dlq_record",
]

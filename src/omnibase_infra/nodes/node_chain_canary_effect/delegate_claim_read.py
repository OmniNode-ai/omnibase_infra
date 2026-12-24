# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""Read from the bus whether a consumer claimed a delegate command (OMN-22211).

The claim store is the consumer's own table and the CLI holds no database
address. The bus shows the same fact: a delegate-skill consumer that claims a
command publishes under its correlation id on the topics its contract declares,
first the downstream delegation request, then run steps and a terminal.

The three answers:

* a record carrying the correlation id on any claim topic is ``claimed``;
* every claim topic read from before the send to its end, with no such record,
  is ``not_claimed``;
* anything that stops that read (no declared topic, an absent topic, a broker
  or authorization error, the wall-clock bound) is ``unread``. It is never
  ``not_claimed``.

The canary's ``_scan_topics_for_correlation`` reads a record-count window and
reports a miss when it stops early, so it cannot say ``not_claimed``.

No consumer group is joined and no offset is committed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaError, TopicAuthorizationFailedError
from aiokafka.structs import TopicPartition

from omnibase_infra.cli.delegate_queue_depth import (
    QUEUE_DEPTH_PROBE_SECONDS,
)
from omnibase_infra.cli.delegate_queue_depth import (
    observe_delegate_queue_depth as observe_queue_backlog,
)
from omnibase_infra.cli.model_delegate_queue_depth import ModelDelegateQueueDepth
from omnibase_infra.enums.enum_delegate_claim_state import EnumDelegateClaimState
from omnibase_infra.event_bus.kafka_auth import build_aiokafka_auth_kwargs_for
from omnibase_infra.models.delegation.model_delegate_claim_read_request import (
    ModelDelegateClaimReadRequest,
)
from omnibase_infra.models.delegation.model_delegate_claim_read_result import (
    ModelDelegateClaimReadResult,
)
from omnibase_infra.topics.topic_namespace import apply_topic_namespace
from omnibase_infra.utils.util_error_sanitization import sanitize_error_message

__all__ = ["observe_delegate_queue_depth", "read_delegate_claim"]

#: Record timestamps come from the producer's clock, so the read starts earlier
#: than the caller's own send time.
_CLOCK_SKEW = timedelta(seconds=60)


def _claim_topics(contract_path: Path) -> tuple[str, ...]:
    """The topics a claiming consumer publishes on, as its contract declares them.

    The downstream delegation command is required: it is the first thing a claim
    publishes, so a contract without it gives no way to say ``not_claimed``.
    """
    contract: Any = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    dispatch = contract["delegation_runtime_dispatch"]["topics"]
    runtime = contract.get("runtime_dispatch") or {}
    terminals = runtime.get("terminal_events") or {}
    declared = (
        dispatch["command"],
        dispatch.get("harness_command"),
        terminals.get("success"),
        terminals.get("failure"),
        runtime.get("run_step_event"),
    )
    return tuple(topic for topic in declared if isinstance(topic, str) and topic)


def observe_delegate_queue_depth(
    *,
    bus: str,
    broker: str,
    command_topic: str,
    consumer_groups: tuple[str, ...],
    correlation_id: UUID,
    contract_path: Path,
    sent_after: datetime,
) -> ModelDelegateQueueDepth:
    """The queue depth, with the claim read from the bus when records are ahead.

    Never raises: it runs on a path that has already failed. ``claim_state``
    stays unread unless the read answered.
    """
    depth = observe_queue_backlog(
        bus=bus,
        broker=broker,
        command_topic=command_topic,
        consumer_groups=consumer_groups,
    )
    if not depth.records_ahead:
        return depth
    claim = asyncio.run(
        read_delegate_claim(
            ModelDelegateClaimReadRequest(
                contract_path=contract_path,
                correlation_id=correlation_id,
                broker=broker,
                sent_after=sent_after,
            )
        )
    )
    return depth.model_copy(
        update={"claim_state": claim.claim_state, "claim_evidence": claim.evidence}
    )


async def read_delegate_claim(
    request: ModelDelegateClaimReadRequest,
) -> ModelDelegateClaimReadResult:
    """Answer one claim question from the bus, within the depth probe's bound."""
    try:
        return await asyncio.wait_for(_read(request), QUEUE_DEPTH_PROBE_SECONDS)
    except TopicAuthorizationFailedError as exc:
        # Named apart: the shared sanitizer withholds this whole message, and
        # its argument is the refused topic names, which a caller must see.
        return ModelDelegateClaimReadResult(
            claim_state=EnumDelegateClaimState.UNREAD,
            evidence=f"the broker refused this principal READ on {exc.args}"[:300],
        )
    except (
        KafkaError,
        OSError,
        TimeoutError,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        return ModelDelegateClaimReadResult(
            claim_state=EnumDelegateClaimState.UNREAD,
            evidence=f"the claim read failed: {sanitize_error_message(exc)}"[:300],
        )


async def _read(
    request: ModelDelegateClaimReadRequest,
) -> ModelDelegateClaimReadResult:
    topics = _claim_topics(request.contract_path)
    physical = {apply_topic_namespace(topic): topic for topic in topics}
    # The topics go to the CONSTRUCTOR: that is what makes aiokafka fetch their
    # metadata and assign their partitions. A consumer that assigns by hand
    # reads cached metadata and sees no partitions for a topic that exists.
    consumer = AIOKafkaConsumer(
        *physical,
        bootstrap_servers=request.broker,
        group_id=None,
        enable_auto_commit=False,
        **build_aiokafka_auth_kwargs_for(request.broker),
    )
    try:
        await consumer.start()
        partitions = {tp: physical[tp.topic] for tp in consumer.assignment()}
        unseen = [topic for topic in topics if topic not in partitions.values()]
        if unseen:
            return ModelDelegateClaimReadResult(
                claim_state=EnumDelegateClaimState.UNREAD,
                evidence=f"the broker showed no partitions for {', '.join(unseen)}",
            )
        ends = await consumer.end_offsets(list(partitions))
        since_ms = int((request.sent_after - _CLOCK_SKEW).timestamp() * 1000)
        starts = await consumer.offsets_for_times(dict.fromkeys(partitions, since_ms))
        pending: set[TopicPartition] = set()
        for partition in partitions:
            start = starts.get(partition)
            if start is not None and start.offset < ends[partition]:
                consumer.seek(partition, start.offset)
                pending.add(partition)
        needle = str(request.correlation_id).encode()
        while pending:
            record = await consumer.getone(*pending)
            partition = TopicPartition(record.topic, record.partition)
            if needle in (record.value or b""):
                return ModelDelegateClaimReadResult(
                    claim_state=EnumDelegateClaimState.CLAIMED,
                    evidence=(
                        f"a record with its correlation id is on {partitions[partition]}"
                    ),
                )
            if await consumer.position(partition) >= ends[partition]:
                pending.discard(partition)
        return ModelDelegateClaimReadResult(
            claim_state=EnumDelegateClaimState.NOT_CLAIMED,
            evidence=(
                "no record with its correlation id since the send on "
                f"{', '.join(topics)}"
            ),
        )
    finally:
        await consumer.stop()

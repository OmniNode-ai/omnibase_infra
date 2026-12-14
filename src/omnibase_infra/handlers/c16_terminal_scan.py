# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Read one delegation terminal off the bus by correlation id (OMN-19181).

Split from the C16 probe so that file only shrinks. The probe wraps the result
in its own ``TerminalObservation``.
"""

from __future__ import annotations

import importlib
import json
import time
from typing import Any


def _kafka_error() -> type[Exception]:
    """aiokafka's base error; OSError for a stand-in client without the errors module."""
    try:
        return importlib.import_module("aiokafka.errors").KafkaError
    except ImportError:
        return OSError


async def scan_terminal(
    topic: str,
    correlation_id: str,
    *,
    bootstrap: str,
    start_window_seconds: float,
    fetch_window_seconds: float,
    wait_seconds: float,
    max_records: int,
) -> tuple[dict[str, Any] | None, str | None]:
    """Read ``topic`` for ``correlation_id`` and return ``(payload, error)``.

    ``(payload, None)`` is the terminal, ``(None, None)`` an absent one and
    ``(None, why)`` a window that left absence unestablished.

    The lessons are chain-canary's own (``_scan_topics_for_correlation``): the
    topic is passed to the CONSTRUCTOR so aiokafka fetches its metadata; the
    backward seek is clamped to each partition's own log start, because a seek
    below it is silently repositioned to the high watermark, past the record
    this scan exists to find; and there is no group id, so no coordinator.
    """
    import asyncio

    from aiokafka import AIOKafkaConsumer

    expected = (OSError, TimeoutError, RuntimeError, ValueError, _kafka_error())

    from omnibase_infra.event_bus.kafka_auth import (
        build_aiokafka_auth_kwargs_from_env,
    )
    from omnibase_infra.topics.topic_namespace import apply_topic_namespace_all

    consumer = AIOKafkaConsumer(
        *apply_topic_namespace_all((topic,)),
        bootstrap_servers=bootstrap,
        enable_auto_commit=False,
        auto_offset_reset="latest",
        **build_aiokafka_auth_kwargs_from_env(),
    )
    needle = correlation_id.encode()
    try:
        await asyncio.wait_for(consumer.start(), timeout=start_window_seconds)
    except expected as exc:
        return None, f"consumer start failed: {type(exc).__name__}"
    try:
        partitions = list(consumer.assignment())
        if not partitions:
            return None, f"topic {topic!r} resolved no partitions for this client"
        ends = await consumer.end_offsets(partitions)
        begins = await consumer.beginning_offsets(partitions)
        per_partition = max(1, max_records // len(partitions))
        for partition in partitions:
            consumer.seek(
                partition, max(begins[partition], ends[partition] - per_partition)
            )
        # Keep reading until the window ends or this run's terminal is found.
        # Catching up to the starting end offsets is not a stop condition: a
        # terminal published after the scan began, inside the window, is still
        # returned. Absence is claimed only when the window ended with every
        # partition read to its captured end; a window that ended short of the
        # end is unobserved. The first scheduled run on dev (35787593146) graded
        # R-DELEG-12 FAIL at a broker-host load near 300 for a terminal that sat at
        # partition 0 offset 809 the whole time. Reported as an error, which
        # grades SKIP -- still red, and named for what actually happened.
        scanned = 0
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            batches = await consumer.getmany(
                timeout_ms=int(fetch_window_seconds * 1000), max_records=500
            )
            for records in batches.values():
                for record in records:
                    scanned += 1
                    if not record.value or needle not in record.value:
                        continue
                    try:
                        envelope = json.loads(record.value.decode("utf-8", "replace"))
                    except ValueError:
                        continue
                    payload = (
                        envelope.get("payload") if isinstance(envelope, dict) else None
                    )
                    if (
                        isinstance(payload, dict)
                        and payload.get("correlation_id") == correlation_id
                    ):
                        return payload, None
        caught_up = True
        for partition in partitions:
            if await consumer.position(partition) < ends[partition]:
                caught_up = False
                break
        if caught_up:
            return None, None
        return None, (
            f"the scan did not reach the end of {topic!r} inside "
            f"{wait_seconds:.0f}s ({scanned} records read), so an absent "
            "terminal is not established"
        )
    except expected as exc:
        return None, f"topic scan failed: {type(exc).__name__}"
    finally:
        try:
            await consumer.stop()
        except (*expected, asyncio.CancelledError):
            pass

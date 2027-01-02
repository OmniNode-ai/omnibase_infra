# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Async Kafka Consumer for Context Integrity Audit Observability (OMN-5240).

Consumes context audit events from Kafka topics and persists them to
PostgreSQL via WriterContextAuditPostgres.

Design Decisions:
    - Per-partition offset tracking: Commit only successfully persisted partitions.
    - Batch processing: Configurable batch size and timeout.
    - Circuit breaker: Resilience via writer's MixinAsyncCircuitBreaker.
    - Health check: HTTP endpoint for Kubernetes probes.
    - Graceful shutdown: Signal handling with drain and commit.

Critical Invariant:
    For each (topic, partition), commit offsets only up to the highest offset
    that has been successfully persisted for that partition.
    Never commit offsets for partitions that had write failures in the batch.

Topics consumed (OMN-5234: context integrity audit event topics):
    - onex.evt.omniclaude.audit-dispatch-validated.v1
    - onex.evt.omniclaude.audit-scope-violation.v1
    - onex.evt.omniclaude.audit-context-budget-exceeded.v1
    - onex.evt.omniclaude.audit-return-bounded.v1
    - onex.evt.omniclaude.audit-compression-triggered.v1

Related Tickets:
    - OMN-5240: Create audit event Kafka consumer (current)
    - OMN-5234: Create audit event schemas and topics in omniclaude (producer)
    - OMN-5239: Add context_audit_events DB migration (table schema)
    - OMN-2934: Skill lifecycle consumer (reference pattern)

Example:
    >>> from omnibase_infra.services.observability.context_audit import (
    ...     ContextAuditConsumer,
    ...     ConfigContextAuditConsumer,
    ... )
    >>>
    >>> config = ConfigContextAuditConsumer(
    ...     kafka_bootstrap_servers="localhost:19092",
    ...     postgres_dsn="postgresql://postgres:secret@localhost:5432/omnibase_infra",
    ... )
    >>> consumer = ContextAuditConsumer(config)
    >>> await consumer.start()
    >>> await consumer.run()

    # Or run as module:
    # python -m omnibase_infra.services.observability.context_audit.consumer
"""

from __future__ import annotations

import asyncio
import json
import logging
import signal
import time
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from urllib.parse import urlparse, urlunparse

import asyncpg
from aiohttp import web
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition
from aiokafka.errors import KafkaError

from omnibase_infra.event_bus.kafka_auth import build_aiokafka_auth_kwargs_from_env
from omnibase_infra.models.model_db_connection_limit import ModelDbConnectionLimit
from omnibase_infra.services.observability.context_audit.config import (
    ConfigContextAuditConsumer,
)
from omnibase_infra.services.observability.context_audit.writer_postgres import (
    WriterContextAuditPostgres,
)
from omnibase_infra.topics.topic_namespace import (
    apply_topic_namespace,
    apply_topic_namespace_all,
)

if TYPE_CHECKING:
    from aiokafka.structs import ConsumerRecord

logger = logging.getLogger(__name__)


# =============================================================================
# Utility Functions
# =============================================================================


def mask_dsn_password(dsn: str) -> str:
    """Mask password in a PostgreSQL DSN for safe logging.

    Args:
        dsn: PostgreSQL connection string.

    Returns:
        DSN with password replaced by '***'.
    """
    try:
        parsed = urlparse(dsn)
        if not parsed.password:
            return dsn
        if parsed.port:
            masked_netloc = f"{parsed.username}:***@{parsed.hostname}:{parsed.port}"
        else:
            masked_netloc = f"{parsed.username}:***@{parsed.hostname}"
        return urlunparse(
            (
                parsed.scheme,
                masked_netloc,
                parsed.path,
                parsed.params,
                parsed.query,
                parsed.fragment,
            )
        )
    except Exception:  # noqa: BLE001 — boundary: returns degraded response
        logger.debug("Failed to parse DSN for masking, returning as-is")
        return dsn


# =============================================================================
# Enums
# =============================================================================


class EnumHealthStatus(StrEnum):
    """Health check status values."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


# =============================================================================
# Consumer Metrics
# =============================================================================


class ConsumerMetrics:
    """Metrics tracking for the context audit consumer."""

    MAX_LATENCY_SAMPLES: int = 100

    def __init__(self) -> None:
        self.messages_received: int = 0
        self.messages_processed: int = 0
        self.messages_failed: int = 0
        self.messages_skipped: int = 0
        self.messages_sent_to_dlq: int = 0
        self.batches_processed: int = 0
        self.last_poll_at: datetime | None = None
        self.last_successful_write_at: datetime | None = None
        # OMN-19356: when traffic last arrived and when it was last skipped.
        # Health compares these with the last write instead of reading the
        # cumulative messages_received count.
        self.last_received_at: datetime | None = None
        self.last_skipped_at: datetime | None = None
        self.started_at: datetime = datetime.now(UTC)
        self._lock = asyncio.Lock()
        self.per_topic_received: dict[str, int] = {}
        self.per_topic_processed: dict[str, int] = {}
        self.per_topic_failed: dict[str, int] = {}
        self.batch_latency_ms: list[float] = []

    async def record_received(self, count: int = 1, topic: str | None = None) -> None:
        async with self._lock:
            self.messages_received += count
            self.last_poll_at = datetime.now(UTC)
            self.last_received_at = self.last_poll_at
            if topic is not None:
                self.per_topic_received[topic] = (
                    self.per_topic_received.get(topic, 0) + count
                )

    async def record_processed(self, count: int = 1, topic: str | None = None) -> None:
        async with self._lock:
            self.messages_processed += count
            self.last_successful_write_at = datetime.now(UTC)
            if topic is not None:
                self.per_topic_processed[topic] = (
                    self.per_topic_processed.get(topic, 0) + count
                )

    async def record_failed(self, count: int = 1, topic: str | None = None) -> None:
        async with self._lock:
            self.messages_failed += count
            if topic is not None:
                self.per_topic_failed[topic] = (
                    self.per_topic_failed.get(topic, 0) + count
                )

    async def record_skipped(self, count: int = 1) -> None:
        async with self._lock:
            self.messages_skipped += count
            self.last_skipped_at = datetime.now(UTC)

    async def record_sent_to_dlq(self, count: int = 1) -> None:
        async with self._lock:
            self.messages_sent_to_dlq += count

    async def record_batch_processed(self, latency_ms: float | None = None) -> None:
        async with self._lock:
            self.batches_processed += 1
            if latency_ms is not None:
                self.batch_latency_ms.append(latency_ms)
                if len(self.batch_latency_ms) > self.MAX_LATENCY_SAMPLES:
                    self.batch_latency_ms = self.batch_latency_ms[
                        -self.MAX_LATENCY_SAMPLES :
                    ]

    async def record_polled(self) -> None:
        async with self._lock:
            self.last_poll_at = datetime.now(UTC)

    async def snapshot(self) -> dict[str, object]:
        async with self._lock:
            latency_stats: dict[str, object] = {}
            if self.batch_latency_ms:
                sorted_latencies = sorted(self.batch_latency_ms)
                latency_stats = {
                    "count": len(sorted_latencies),
                    "min_ms": sorted_latencies[0],
                    "max_ms": sorted_latencies[-1],
                    "avg_ms": sum(sorted_latencies) / len(sorted_latencies),
                    "p50_ms": sorted_latencies[len(sorted_latencies) // 2],
                    "p99_ms": sorted_latencies[
                        min(
                            int(len(sorted_latencies) * 0.99),
                            len(sorted_latencies) - 1,
                        )
                    ],
                }
            return {
                "messages_received": self.messages_received,
                "messages_processed": self.messages_processed,
                "messages_failed": self.messages_failed,
                "messages_skipped": self.messages_skipped,
                "messages_sent_to_dlq": self.messages_sent_to_dlq,
                "batches_processed": self.batches_processed,
                "last_poll_at": (
                    self.last_poll_at.isoformat() if self.last_poll_at else None
                ),
                "last_successful_write_at": (
                    self.last_successful_write_at.isoformat()
                    if self.last_successful_write_at
                    else None
                ),
                "started_at": self.started_at.isoformat(),
                "uptime_seconds": (datetime.now(UTC) - self.started_at).total_seconds(),
                "per_topic_received": dict(self.per_topic_received),
                "per_topic_processed": dict(self.per_topic_processed),
                "per_topic_failed": dict(self.per_topic_failed),
                "batch_latency_stats": latency_stats,
            }


# =============================================================================
# Context Audit Consumer
# =============================================================================


class ContextAuditConsumer:
    """Async Kafka consumer for context integrity audit observability events.

    Subscribes to all context audit topics and persists events to PostgreSQL
    via WriterContextAuditPostgres.

    Features:
        - Batch processing with configurable size and timeout
        - Per-partition offset tracking (at-least-once delivery)
        - Circuit breaker for database resilience
        - DLQ forwarding for permanently failed messages
        - HTTP health check endpoint for Kubernetes probes
        - Graceful shutdown with SIGTERM/SIGINT handling

    Attributes:
        config: Consumer configuration.
        metrics: Processing metrics.
    """

    def __init__(self, config: ConfigContextAuditConsumer) -> None:
        """Initialize the consumer.

        Args:
            config: Consumer configuration loaded from environment.
        """
        self.config = config
        self.metrics = ConsumerMetrics()

        self._consumer: AIOKafkaConsumer | None = None
        self._producer: AIOKafkaProducer | None = None
        self._pool: asyncpg.Pool | None = None
        self._writer: WriterContextAuditPostgres | None = None
        self._running = False
        self._shutdown_event = asyncio.Event()

    async def start(self) -> None:
        """Initialize Kafka consumer, producer, and PostgreSQL pool.

        Raises:
            Exception: If connection to Kafka or PostgreSQL fails.
        """
        logger.info(
            "Starting ContextAuditConsumer",
            extra={
                "bootstrap_servers": self.config.kafka_bootstrap_servers,
                "group_id": self.config.kafka_group_id,
                "topics": self.config.topics,
                "postgres_dsn": mask_dsn_password(self.config.postgres_dsn),
                "batch_size": self.config.batch_size,
            },
        )

        # PostgreSQL pool
        self._pool = await ModelDbConnectionLimit.open_pool(
            "context_audit_consumer", self.config.postgres_dsn
        )

        # Writer
        self._writer = WriterContextAuditPostgres(
            pool=self._pool,
            circuit_breaker_threshold=self.config.circuit_breaker_threshold,
            circuit_breaker_reset_timeout=self.config.circuit_breaker_reset_timeout,
            circuit_breaker_half_open_successes=self.config.circuit_breaker_half_open_successes,
        )

        # Kafka consumer
        self._consumer = AIOKafkaConsumer(
            *apply_topic_namespace_all(self.config.topics),
            bootstrap_servers=self.config.kafka_bootstrap_servers,
            group_id=self.config.kafka_group_id,
            auto_offset_reset=self.config.auto_offset_reset,
            enable_auto_commit=self.config.enable_auto_commit,
            session_timeout_ms=self.config.session_timeout_ms,
            heartbeat_interval_ms=self.config.heartbeat_interval_ms,
            max_poll_interval_ms=self.config.max_poll_interval_ms,
            value_deserializer=lambda v: v,
            **build_aiokafka_auth_kwargs_from_env(),
        )
        await self._consumer.start()

        # Kafka producer (for DLQ)
        if self.config.dlq_enabled:
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.config.kafka_bootstrap_servers,
                value_serializer=lambda v: v,
                **build_aiokafka_auth_kwargs_from_env(),
            )
            await self._producer.start()

        self._running = True
        logger.info("ContextAuditConsumer started successfully")

    async def stop(self) -> None:
        """Gracefully stop consumer, producer, and pool."""
        logger.info("Stopping ContextAuditConsumer")
        self._running = False
        self._shutdown_event.set()

        if self._consumer:
            try:
                await self._consumer.stop()
            except Exception:  # noqa: BLE001 — boundary: logs warning and degrades
                logger.warning("Error stopping Kafka consumer", exc_info=True)

        if self._producer:
            try:
                await self._producer.stop()
            except Exception:  # noqa: BLE001 — boundary: logs warning and degrades
                logger.warning("Error stopping Kafka producer", exc_info=True)

        if self._pool:
            try:
                await self._pool.close()
            except Exception:  # noqa: BLE001 — boundary: logs warning and degrades
                logger.warning("Error closing PostgreSQL pool", exc_info=True)

        logger.info("ContextAuditConsumer stopped")

    def _parse_message(self, record: ConsumerRecord) -> dict[str, object] | None:
        """Parse and decode a Kafka message.

        Args:
            record: Raw Kafka consumer record.

        Returns:
            Parsed dict or None if invalid.
        """
        try:
            raw = json.loads(record.value.decode("utf-8"))
            if isinstance(raw, dict):
                return dict(raw)
            elif isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
                # Legacy fixture format: array-wrapped single event
                logger.warning(
                    "Unwrapping array-wrapped legacy message",
                    extra={"topic": record.topic, "offset": record.offset},
                )
                return dict(raw[0])
            else:
                return None
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
            logger.warning(
                "Failed to parse Kafka message",
                extra={
                    "topic": record.topic,
                    "partition": record.partition,
                    "offset": record.offset,
                },
            )
            return None

    async def _send_to_dlq(self, record: ConsumerRecord, reason: str) -> None:
        """Forward a failed message to the dead letter queue.

        Args:
            record: Original Kafka consumer record.
            reason: Failure reason for DLQ metadata.
        """
        if not self.config.dlq_enabled or not self._producer:
            logger.warning(
                "DLQ disabled, dropping message",
                extra={
                    "topic": record.topic,
                    "offset": record.offset,
                    "reason": reason,
                },
            )
            return

        dlq_payload = json.dumps(
            {
                "original_topic": record.topic,
                "original_partition": record.partition,
                "original_offset": record.offset,
                "failure_reason": reason,
                "failed_at": datetime.now(UTC).isoformat(),
                "payload": record.value.decode("utf-8", errors="replace"),
            }
        ).encode("utf-8")

        try:
            await self._producer.send_and_wait(
                apply_topic_namespace(self.config.dlq_topic), value=dlq_payload
            )
            await self.metrics.record_sent_to_dlq()
            logger.warning(
                "Message sent to DLQ",
                extra={
                    "dlq_topic": self.config.dlq_topic,
                    "original_topic": record.topic,
                    "offset": record.offset,
                    "reason": reason,
                },
            )
        except Exception:
            logger.exception("Failed to send message to DLQ")

    async def _process_batch(
        self,
        batch: list[ConsumerRecord],
    ) -> dict[TopicPartition, int]:
        """Process a batch of Kafka messages.

        All audit events go into a single list regardless of topic — the table
        schema captures event_type so no routing is needed.

        Args:
            batch: List of Kafka consumer records.

        Returns:
            Dict mapping TopicPartition to max committed offset.
        """
        audit_events: list[dict[str, object]] = []
        partition_offsets: dict[TopicPartition, int] = {}
        failed_partitions: set[TopicPartition] = set()

        # Parse all messages
        for record in batch:
            await self.metrics.record_received(topic=record.topic)
            parsed = self._parse_message(record)
            if parsed is None:
                await self._send_to_dlq(record, "parse_error")
                await self.metrics.record_skipped()
                continue

            audit_events.append(parsed)
            tp = TopicPartition(record.topic, record.partition)
            current = partition_offsets.get(tp, -1)
            if record.offset > current:
                partition_offsets[tp] = record.offset

        assert self._writer is not None

        batch_start = time.monotonic()

        # Write all audit events
        if audit_events:
            try:
                count = await self._writer.write_audit_events(audit_events)
                await self.metrics.record_processed(count=count)
            except Exception:
                logger.exception("Failed to write context audit events batch")
                await self.metrics.record_failed(count=len(audit_events))
                # Mark all partitions as failed
                for record in batch:
                    failed_partitions.add(
                        TopicPartition(record.topic, record.partition)
                    )

        batch_latency = (time.monotonic() - batch_start) * 1000
        await self.metrics.record_batch_processed(latency_ms=batch_latency)

        # Exclude failed partitions from commit
        return {
            tp: offset
            for tp, offset in partition_offsets.items()
            if tp not in failed_partitions
        }

    async def run(self) -> None:
        """Main consumer loop.

        Polls Kafka in batches, writes to PostgreSQL, commits offsets.
        Runs until stop() is called or SIGTERM received.
        """
        assert self._consumer is not None

        batch_timeout_s = self.config.batch_timeout_ms / 1000.0
        poll_timeout_s = batch_timeout_s + self.config.poll_timeout_buffer_seconds

        logger.info(
            "ContextAuditConsumer entering run loop",
            extra={
                "batch_size": self.config.batch_size,
                "batch_timeout_s": batch_timeout_s,
            },
        )

        while self._running:
            batch: list[ConsumerRecord] = []
            deadline = time.monotonic() + batch_timeout_s

            # Accumulate messages until batch_size or timeout
            while len(batch) < self.config.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    records = await asyncio.wait_for(
                        self._consumer.getmany(
                            timeout_ms=int(remaining * 1000),
                            max_records=self.config.batch_size - len(batch),
                        ),
                        timeout=poll_timeout_s,
                    )
                    await self.metrics.record_polled()
                    for tp_records in records.values():
                        batch.extend(tp_records)
                except TimeoutError:
                    await self.metrics.record_polled()
                    break
                except KafkaError:
                    logger.exception("Kafka poll error")
                    await asyncio.sleep(1.0)
                    break

            if not batch:
                continue

            # Process batch
            try:
                committed = await self._process_batch(batch)
                if committed and self._consumer:
                    # Commit offsets (offset + 1 per Kafka convention)
                    await self._consumer.commit(
                        {tp: offset + 1 for tp, offset in committed.items()}
                    )
            except Exception:
                logger.exception("Unhandled error in batch processing")

        logger.info("ContextAuditConsumer run loop exited")

    # =========================================================================
    # Health Check
    # =========================================================================

    def _build_health_response(self) -> tuple[dict[str, object], int]:
        """Build health check response dict and HTTP status code.

        Idle-aware health: When the consumer is running and polling Kafka but
        has no incoming traffic (messages_received == 0), it is considered idle
        — not unhealthy. Write staleness only applies when the consumer has
        received messages that should have produced writes.

        Returns:
            Tuple of (response_dict, http_status_code).
        """
        now = datetime.now(UTC)
        last_write = self.metrics.last_successful_write_at
        last_poll = self.metrics.last_poll_at

        write_age = (now - last_write).total_seconds() if last_write else None

        # OMN-19356: staleness counts only traffic that arrived AFTER the last
        # write or skip. Reading the cumulative messages_received count made
        # every quiet gap longer than the staleness window look like a stalled
        # writer once a single event had arrived, so autoheal restart-cycled
        # the container on quiet topics.
        last_progress = max(
            (t for t in (last_write, self.metrics.last_skipped_at) if t is not None),
            default=None,
        )
        last_received = self.metrics.last_received_at
        unhandled_traffic = last_received is not None and (
            last_progress is None or last_received > last_progress
        )
        progress_age = (now - last_progress).total_seconds() if last_progress else None
        poll_age = (now - last_poll).total_seconds() if last_poll else None

        # Idle: running but no messages received since startup (lag=0, caught up)
        idle = self._running and self.metrics.messages_received == 0

        if not self._running:
            status = EnumHealthStatus.UNHEALTHY
        elif (
            poll_age is None
            or poll_age > self.config.health_check_poll_staleness_seconds
        ) or (
            progress_age is not None
            and progress_age > self.config.health_check_staleness_seconds
            and unhandled_traffic
        ):
            status = EnumHealthStatus.DEGRADED
        else:
            status = EnumHealthStatus.HEALTHY

        http_code = 200 if status == EnumHealthStatus.HEALTHY else 503
        response: dict[str, object] = {
            "status": str(status),
            "running": self._running,
            "idle": idle,
            "last_successful_write_at": (
                last_write.isoformat() if last_write else None
            ),
            "last_poll_at": last_poll.isoformat() if last_poll else None,
            "write_age_seconds": write_age,
            "poll_age_seconds": poll_age,
        }
        if self._writer:
            response["circuit_breaker"] = self._writer.get_circuit_breaker_state()
        return response, http_code

    async def _health_handler(self, request: web.Request) -> web.Response:
        """HTTP handler for GET /health.

        Args:
            request: Incoming aiohttp request.

        Returns:
            JSON response with health status.
        """
        response, http_code = self._build_health_response()
        return web.json_response(response, status=http_code)

    async def run_with_health_check(self) -> None:
        """Run consumer and health check server concurrently.

        Handles SIGTERM/SIGINT for graceful shutdown.
        """
        loop = asyncio.get_running_loop()

        # Setup signal handlers
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(self.stop()))

        app = web.Application()
        app.router.add_get("/health", self._health_handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(
            runner,
            host=self.config.health_check_host,
            port=self.config.health_check_port,
        )
        await site.start()

        logger.info(
            "Health check server started",
            extra={
                "host": self.config.health_check_host,
                "port": self.config.health_check_port,
            },
        )

        try:
            await self.run()
        finally:
            await runner.cleanup()


# =============================================================================
# Entry Point
# =============================================================================


async def _main() -> None:
    """Main entry point for running the consumer as a module."""
    import os

    from omnibase_infra.utils.util_consumer_restart import run_with_restart

    logging.basicConfig(
        level=getattr(
            logging, os.getenv("ONEX_LOG_LEVEL", "INFO").upper(), logging.INFO
        ),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    shutdown_event = asyncio.Event()
    # Mutable ref so signal handler can stop the active consumer instance
    active_consumer: list[ContextAuditConsumer | None] = [None]

    def _on_signal() -> None:
        shutdown_event.set()
        if active_consumer[0] is not None:
            asyncio.get_running_loop().create_task(active_consumer[0].stop())

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _on_signal)

    async def _run_once() -> None:
        # Why: Runtime factory dispatch accepts this dynamic constructor shape.
        config = ConfigContextAuditConsumer()  # type: ignore[call-arg]
        consumer = ContextAuditConsumer(config)
        active_consumer[0] = consumer
        try:
            await consumer.start()
            await consumer.run_with_health_check()
        finally:
            active_consumer[0] = None
            try:
                await asyncio.wait_for(consumer.stop(), timeout=10.0)
            except TimeoutError:
                logger.warning("consumer.stop() timed out after 10s")

    await run_with_restart(
        _run_once,
        name="ContextAuditConsumer",
        shutdown_event=shutdown_event,
    )


if __name__ == "__main__":
    asyncio.run(_main())


__all__ = [
    "ContextAuditConsumer",
    "ConsumerMetrics",
    "EnumHealthStatus",
    "mask_dsn_password",
]

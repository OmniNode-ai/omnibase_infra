# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runtime-owned delivery and source acknowledgement for the gateway edge."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import httpx

from omnibase_core.container import ModelONEXContainer
from omnibase_core.models.runtime.model_transport_message import ModelTransportMessage
from omnibase_infra.event_bus.kafka_transport import KafkaTransport
from omnibase_infra.event_bus.topic_constants import (
    get_dlq_topic_for_original,
    is_dlq_topic,
)
from omnibase_infra.handlers.kafka_group_peer import pull_consumer_served_by_peer
from omnibase_infra.idempotency import ProtocolIdempotencyStore
from omnibase_infra.nodes.node_bus_forwarder_effect.models import (
    ModelGatewayEgressHealth,
    ModelGatewayForwarderConfig,
    ModelGatewayHttpsIngestConfig,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_egress_health import (
    publish_egress_health,
    record_delivery,
    record_denial,
)
from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_forwarder import (
    GatewayEgressDeniedError,
    GatewayRecordRefusedError,
    ProtocolGatewayPublisher,
    ServiceGatewayForwarder,
)
from omnibase_infra.protocols.protocol_gateway_transport import (
    ProtocolGatewayTransport,
)
from omnibase_infra.utils import sanitize_error_message

logger = logging.getLogger(__name__)

_DIRECTIONS: tuple[Literal["outbound", "inbound"], ...] = ("outbound", "inbound")


class ProtocolGatewayConsumer(Protocol):
    """Concrete pull surface used by the Kafka-backed gateway runtime."""

    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def poll(
        self,
        *,
        max_messages: int,
        timeout_ms: int,
    ) -> Sequence[ModelTransportMessage]: ...

    async def commit(self, message: object) -> None: ...

    async def nack(self, message: object) -> None: ...


# The delivery loop's real sources (``KafkaTransport``) carry three optional
# capabilities beyond the ``ProtocolGatewayConsumer`` pull surface above:
# ``restart_consumer`` (recreate ONLY the consumer-side client -- a fresh
# group join -- without touching the shared producer another direction and
# status/heartbeat publishing may also depend on; see
# ``KafkaTransport.restart_consumer``), ``has_group_membership`` (a
# best-effort local assignment probe), and ``send`` (the same object is also
# a producer, for best-effort dead-lettering). None of these are declared as
# their own ``Protocol`` -- the architecture validator enforces one
# ``Protocol`` class per file, and ``ProtocolGatewayConsumer`` above already
# occupies this file's slot -- so they are duck-typed via
# ``getattr``/``callable`` instead. Absence of any of them (e.g. the
# unit-test fakes that only implement poll/commit/nack) degrades gracefully:
# no dead-letter, no forced recreate, no membership signal, never an error.
#
# NOTE: watchdog recovery deliberately does NOT use ``close()``/``start()``
# (OMN-15748). Those stop/start BOTH the consumer and the producer, and a
# single ``KafkaTransport`` instance backs one direction's consumer AND the
# other direction's outbound publish (plus status/heartbeat) -- see
# ``runtime/gateway_forwarder.py``'s ``local_bus``/``cloud_bus`` wiring.
# ``restart_consumer`` is the consumer-scoped alternative.


def _build_quarantine_payload(
    *,
    direction: Literal["outbound", "inbound"],
    message: ModelTransportMessage,
    error: Exception,
    classification: str,
    context: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize a quarantined record's forensic context for the DLQ.

    ``failure_class`` carries the caller's classification rather than a
    constant: the three classes that reach this path -- a record that cannot
    decode, a record this gateway refuses to carry, and a record the
    DESTINATION refused to authorize (OMN-17201) -- have three different
    upstream owners, and the DLQ consumer cannot tell them apart from the
    bytes alone.

    ``context`` carries typed, caller-supplied facts as their own fields
    instead of relying on the message string. This is not a way around
    ``sanitize_error_message`` -- that redactor exists because an arbitrary
    exception string may have interpolated a credential, and it stays applied
    to ``error_message`` verbatim. ``context`` is the opposite case: a fixed
    set of values the CALLER already holds as typed attributes, none of them
    sourced from the record payload. It was added because the redactor is a
    substring matcher over the whole message and ``authorization`` is one of
    its patterns, so an authorization-denial reason redacts to its own type
    name -- structurally correct and operationally useless, since the operator
    needs the topic and the principal to know which ACL to grant.
    """
    payload: dict[str, object] = {
        "original_topic": message.topic,
        "original_partition": message.partition,
        "original_offset": message.offset,
        "direction": direction,
        "failure_class": f"gateway_{classification.replace('-', '_')}_record",
        "error_type": type(error).__name__,
        "error_message": sanitize_error_message(error),
    }
    if context:
        payload.update(context)
    return json.dumps(payload).encode("utf-8")


class NodeGatewayDelivery:
    """Poll both legs and acknowledge only after durable destination delivery.

    Cross-cluster Kafka cannot make the destination publish and source offset
    commit one atomic transaction.  The explicit order is therefore:

    1. reject or transform the source envelope at the gateway trust boundary;
    2. await the destination broker acknowledgement;
    3. durably record the envelope ID in the edge-local store;
    4. commit the source offset.

    If step 4 fails, a restarted consumer sees the durable marker, skips the
    destination publish, and commits the redelivered source record.  The
    irreducible publish-to-marker crash window remains at-least-once and is
    observable through the stable envelope ID; downstream execution must use
    that same ID as its idempotency key.
    """

    def __init__(
        self,
        *,
        config: ModelGatewayForwarderConfig,
        forwarder: ServiceGatewayForwarder,
        local_consumer: ProtocolGatewayConsumer,
        cloud_consumer: ProtocolGatewayConsumer,
        idempotency_store: ProtocolIdempotencyStore,
        dead_letter: ProtocolGatewayPublisher | None,
        poll_timeout_ms: int = 1_000,
        watchdog_stale_seconds: float | None = None,
        egress_health_path: Path | None = None,
    ) -> None:
        self._config = config
        # OMN-27600: where a record is quarantined when its source cannot publish
        # (an HTTPS pull, the container's bus). Without it such a refusal would
        # never be durable and one bad record would hold the direction forever.
        self._dead_letter = dead_letter
        self._forwarder = forwarder
        self._local_consumer = local_consumer
        self._cloud_consumer = cloud_consumer
        # OMN-17201: outbound egress denial/delivery counters. Always counted
        # in process; published to a file only when a path is given, which is
        # what the container healthcheck reads (see
        # ``service_gateway_egress_health``).
        self._egress_health_path = egress_health_path
        self._egress_health = ModelGatewayEgressHealth()
        self._idempotency_store = idempotency_store
        self._poll_timeout_ms = poll_timeout_ms
        # The two directional loops share one process and one durable marker
        # namespace. Serialize the check -> publish -> marker -> commit sequence
        # so the same envelope cannot race through both directions before either
        # loop records it.
        self._delivery_lock = asyncio.Lock()
        self._tasks: list[asyncio.Task[None]] = []
        self._direction_sources: dict[
            Literal["outbound", "inbound"], ProtocolGatewayConsumer
        ] = {"outbound": local_consumer, "inbound": cloud_consumer}
        self._direction_tasks: dict[
            Literal["outbound", "inbound"], asyncio.Task[None]
        ] = {}
        # Membership-loss watchdog state (OMN-15748/OMN-15690). A silent
        # aiokafka max_poll_interval_ms idle-eviction raises zero exception,
        # so the exception-triggered reconnect supervision in
        # runtime/gateway_forwarder.py structurally cannot observe it -- this
        # watchdog is the independent detection path. Reuses the
        # already-contract-declared but previously unwired
        # ``max_silence_window_seconds`` as its staleness threshold.
        self._last_progress_monotonic: dict[Literal["outbound", "inbound"], float] = {}
        self._membership_lost_streak: dict[Literal["outbound", "inbound"], int] = {}
        self._watchdog_degraded: set[Literal["outbound", "inbound"]] = set()
        # Directions currently mid-recovery: ``_run_direction`` checks this to
        # tell a watchdog-initiated ``stale_task.cancel()`` apart from a real
        # shutdown/failure cancel, so it can return cleanly instead of
        # re-raising CancelledError. Without this, the cancelled task's
        # CancelledError would surface through ``wait()`` (a BaseException,
        # escaping ``except Exception`` in the composition root's supervisor)
        # and kill the whole process on every watchdog recovery (OMN-15748).
        self._watchdog_recovering: set[Literal["outbound", "inbound"]] = set()
        self._watchdog_stale_seconds = (
            watchdog_stale_seconds
            if watchdog_stale_seconds is not None
            else float(config.max_silence_window_seconds)
        )
        self._watchdog_tick_seconds = min(self._watchdog_stale_seconds / 4, 30.0)

    @staticmethod
    async def supply_https_ingest(
        ingest: ModelGatewayHttpsIngestConfig,
        *,
        tenant_slug: str,
        resolve_secret: Callable[[str], Awaitable[str | None]],
        client: httpx.AsyncClient,
        transport: ProtocolGatewayTransport,
        now: Callable[[], datetime],
    ) -> tuple[ProtocolGatewayPublisher, httpx.AsyncClient]:
        """The outbound HTTPS publisher, its bearer minted per publish (OMN-27802).

        Reached here, like ``supply_https_inbound``, so the runtime entry point
        builds the leg through the one node class it already imports. An
        unresolved credential refuses to start: there is no fallback to the
        direct-MSK leg the ruling retires (OMN-16459 / OMN-15692 ruling 39).
        """
        # Local imports, for the reason on ``supply_https_inbound``.
        from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_attach_token_source import (
            build_attach_token_source,
        )
        from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_ingest import (
            NodeGatewayHttpsIngest,
        )

        if not await resolve_secret(ingest.credential_ref):
            raise ValueError(
                "gateway https ingest leg is declared but its credential reference "
                f"{ingest.credential_ref} did not resolve in the secret store; the "
                "process refuses to start rather than fall back to the direct-MSK "
                "leg the ruling retires (OMN-16459 / OMN-15692 ruling 39)"
            )
        return (
            NodeGatewayHttpsIngest(
                config=ingest,
                tenant_slug=tenant_slug,
                client=client,
                resolve_token=build_attach_token_source(
                    resolve_secret=resolve_secret,
                    credential_ref=ingest.credential_ref,
                    transport=transport,
                    now=now,
                ),
            ),
            client,
        )

    @staticmethod
    async def supply_https_inbound(
        container: ModelONEXContainer,
        config: ModelGatewayForwarderConfig,
        *,
        resolve_secret: Callable[[str], Awaitable[str | None]],
        client_factory: Callable[[], httpx.AsyncClient] = httpx.AsyncClient,
    ) -> None:
        """Put the declared HTTPS inbound source in the container (OMN-27600).

        Called by whoever owns the container, before ``run_gateway_forwarder``.
        Lives here, like ``NodeLaneMirror.open_source``, so the runtime entry point
        reaches the source through the one node class it already imports.
        """
        # Local import: the source module imports this module's consumer surface.
        from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
            register_gateway_https_inbound_source,
        )

        await register_gateway_https_inbound_source(
            container,
            config,
            resolve_secret=resolve_secret,
            client_factory=client_factory,
        )

    @staticmethod
    async def open_legs(
        container: ModelONEXContainer,
        config: ModelGatewayForwarderConfig,
        *,
        kafka_legs: Mapping[str, KafkaTransport],
        publisher_for: Callable[[KafkaTransport], ProtocolGatewayPublisher],
    ) -> tuple[
        ProtocolGatewayConsumer,
        ProtocolGatewayPublisher,
        ProtocolGatewayConsumer,
        ProtocolGatewayPublisher | None,
    ]:
        """The unstarted local source and publisher, inbound source, cloud publisher.

        The inbound source always comes from the container (OMN-27600). A
        deployment that pulls from the cloud broker has its Kafka leg registered
        here; an HTTPS one must already hold the source. The local leg is the
        resolved Kafka leg, or the machine's own bus from the container. The cloud
        publisher is the broker's, and None for an edge that has no cloud broker.
        """
        # Local import, for the reason on ``supply_https_inbound``.
        from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_container_bus import (
            resolve_gateway_container_bus,
        )
        from omnibase_infra.nodes.node_bus_forwarder_effect.services.service_gateway_https_inbound_source import (
            register_gateway_inbound_source,
            resolve_gateway_inbound_source,
        )

        kafka_local, kafka_cloud = kafka_legs.get("local"), kafka_legs.get("cloud")
        local: ProtocolGatewayConsumer
        publisher: ProtocolGatewayPublisher
        if kafka_local is not None:
            local, publisher = kafka_local, publisher_for(kafka_local)
        else:
            local = publisher = await resolve_gateway_container_bus(container, config)
        cloud_publisher: ProtocolGatewayPublisher | None = None
        if kafka_cloud is not None:
            await register_gateway_inbound_source(container, kafka_cloud)
            cloud_publisher = publisher_for(kafka_cloud)
        inbound = await resolve_gateway_inbound_source(container)
        return local, publisher, inbound, cloud_publisher

    async def start(self) -> None:
        """Start one bounded pull loop per direction."""
        if self._tasks:
            return
        await self._idempotency_store.cleanup_expired(self._retention_seconds)
        now = time.monotonic()
        self._last_progress_monotonic = {"outbound": now, "inbound": now}
        self._membership_lost_streak = {"outbound": 0, "inbound": 0}
        self._watchdog_degraded.clear()
        self._tasks = [
            self._spawn_direction_task("outbound"),
            self._spawn_direction_task("inbound"),
            asyncio.create_task(
                self._run_cleanup_loop(),
                name="gateway-delivery-dedupe-cleanup",
            ),
            asyncio.create_task(
                self._run_watchdog_loop(),
                name="gateway-delivery-watchdog",
            ),
        ]

    def _spawn_direction_task(
        self, direction: Literal["outbound", "inbound"]
    ) -> asyncio.Task[None]:
        source = self._direction_sources[direction]
        task = asyncio.create_task(
            self._run_direction(direction, source),
            name=f"gateway-delivery-{direction}",
        )
        self._direction_tasks[direction] = task
        return task

    async def wait(self) -> None:
        """Propagate a delivery-loop failure to the composition root.

        Awaits the LIVE task set, not a one-time snapshot: a watchdog-initiated
        direction recovery (``_recover_stalled_direction``) replaces that
        direction's entry in ``self._tasks`` in place with a fresh task, and
        this loop re-reads ``self._tasks`` after every wake so it picks up the
        replacement and keeps supervising it. The superseded task's own
        completion is a clean return (``_run_direction``'s
        ``_watchdog_recovering`` check), never a propagated CancelledError, so
        a watchdog recovery is invisible here -- it neither raises nor ends
        ``wait()`` (OMN-15748; a plain ``asyncio.gather(*self._tasks)`` over a
        frozen snapshot previously re-raised the cancelled task's
        CancelledError from this call, which the composition root's
        exception-triggered supervisor cannot distinguish from a real fault).

        The ``asyncio.wait`` below is bounded by ``_watchdog_tick_seconds``
        rather than waiting unboundedly for the next completion (CodeRabbit
        finding on this PR). ``_recover_stalled_direction`` splices the
        replacement task into ``self._tasks`` only AFTER the stale task has
        already finished and this loop has already woken and rebuilt
        ``watched`` from the (still stale-only) task list -- an unbounded
        wait would then block on the remaining old tasks with no further
        wakeup until one of THEM completes, so the replacement would never
        be picked up and a real exception on the recovered direction would
        go unsupervised. The bound guarantees this loop revisits
        ``self._tasks`` at least once per watchdog tick even with zero new
        completions.
        """
        if not self._tasks:
            raise RuntimeError("gateway delivery node is not started")
        watched: set[asyncio.Task[None]] = set(self._tasks)
        while watched:
            done, watched = await asyncio.wait(
                watched,
                timeout=self._watchdog_tick_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                if task.cancelled():
                    # Only a watchdog-initiated recovery (or a stop() call
                    # racing this loop) cancels a tracked task; either way it
                    # is not a supervised failure.
                    continue
                exc = task.exception()
                if exc is not None:
                    raise exc
            # Pick up any watchdog-spawned replacement task not yet tracked --
            # including one that raced ahead and already finished (with an
            # exception) before this rescan, which the bounded timeout above
            # guarantees we reach even without a completion to wake us.
            for task in self._tasks:
                if task in watched:
                    continue
                if not task.done() or (
                    not task.cancelled() and task.exception() is not None
                ):
                    watched.add(task)

    async def stop(self) -> None:
        """Cancel pull loops without acknowledging any in-flight source record."""
        tasks = list(self._tasks)
        self._tasks.clear()
        self._direction_tasks.clear()
        self._watchdog_degraded.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def deliver_message(
        self,
        direction: Literal["outbound", "inbound"],
        source: ProtocolGatewayConsumer,
        message: ModelTransportMessage,
    ) -> None:
        """Serialize and deliver one record in the durable acknowledgement order."""
        async with self._delivery_lock:
            await self._deliver_message_locked(direction, source, message)

    async def deliver_messages(
        self,
        direction: Literal["outbound", "inbound"],
        source: ProtocolGatewayConsumer,
        messages: Sequence[ModelTransportMessage],
    ) -> None:
        """Use one HTTPS request for an all-valid outbound poll batch.

        A batch with a malformed, refused, or already-marked record falls back
        to the established record path so a permanent poison pill is
        quarantined without blocking its valid neighbours.
        """
        if (
            direction != "outbound"
            or self._config.https_ingest is None
            or len(messages) <= 1
        ):
            for message in messages:
                await self.deliver_message(direction, source, message)
            return
        async with self._delivery_lock:
            try:
                envelopes = [
                    self._forwarder.decode_outbound_message(message)
                    for message in messages
                ]
                for message in messages:
                    self._forwarder.validate_outbound_message(message)
                domain = f"gateway:{self._config.tenant_identity.tenant_slug}"
                batch_envelope_ids: set[object] = set()
                for envelope in envelopes:
                    if envelope.envelope_id in batch_envelope_ids:
                        # The persistent marker only sees completed deliveries.
                        # Refuse the batch before it can publish two records with
                        # the same local envelope identity, then use the existing
                        # sequential path: it marks and commits the first record,
                        # and commits the redelivery of the second without a
                        # second destination publish.
                        raise GatewayRecordRefusedError(
                            "batch contains duplicate envelope_id"
                        )
                    batch_envelope_ids.add(envelope.envelope_id)
                    if await self._idempotency_store.is_processed(
                        envelope.envelope_id, domain=domain
                    ):
                        raise GatewayRecordRefusedError("batch contains prior delivery")
                await self._forwarder.forward_outbound_messages(list(messages))
                for message, envelope in zip(messages, envelopes, strict=True):
                    await self._idempotency_store.mark_processed(
                        envelope.envelope_id,
                        domain=domain,
                        correlation_id=envelope.correlation_id,
                    )
                    await source.commit(message)
                    self._egress_health = record_delivery(
                        self._egress_health, now=datetime.now(UTC)
                    )
                publish_egress_health(self._egress_health, self._egress_health_path)
            except GatewayRecordRefusedError:
                for message in messages:
                    await self._deliver_message_locked(direction, source, message)
            except Exception:
                for message in messages:
                    await source.nack(message)
                raise

    async def _deliver_message_locked(
        self,
        direction: Literal["outbound", "inbound"],
        source: ProtocolGatewayConsumer,
        message: ModelTransportMessage,
    ) -> None:
        """Deliver one record while holding the process-wide delivery lock."""
        try:
            # OMN-17981: the outbound leg synthesises an envelope around a flat
            # record whose wire headers identify it, so the dedupe key it marks
            # here is the same one _forward_outbound_message publishes under.
            # Inbound keeps the strict decode -- see decode_outbound_message.
            envelope = (
                self._forwarder.decode_outbound_message(message)
                if direction == "outbound"
                else self._forwarder.decode_message(message)
            )
        except asyncio.CancelledError:
            raise
        except Exception as decode_error:
            # A permanently malformed record can never decode no matter how
            # many times it is redelivered -- routing it through the nack
            # path below would seek back to the same offset and re-crash
            # forever (OMN-15748 poison-pill DoS). Quarantine instead: log,
            # best-effort dead-letter, commit past it, keep the loop alive.
            quarantined = await self._quarantine_undecodable_message(
                direction, source, message, decode_error
            )
            if not quarantined:
                raise RuntimeError(
                    "gateway quarantine was not durable; retaining source offset"
                ) from decode_error
            return
        domain = f"gateway:{self._config.tenant_identity.tenant_slug}"
        try:
            if direction == "outbound":
                self._forwarder.validate_outbound_message(message)
            else:
                self._forwarder.validate_inbound_message(message)

            if await self._idempotency_store.is_processed(
                envelope.envelope_id,
                domain=domain,
            ):
                logger.info(
                    "Gateway duplicate suppressed envelope_id=%s direction=%s "
                    "source_topic=%s source_partition=%s source_offset=%s",
                    envelope.envelope_id,
                    direction,
                    message.topic,
                    message.partition,
                    message.offset,
                )
                await source.commit(message)
                return

            if direction == "outbound":
                await self._forwarder.forward_outbound_message(message)
            else:
                await self._forwarder.consume_inbound_message(message)

            await self._idempotency_store.mark_processed(
                envelope.envelope_id,
                domain=domain,
                correlation_id=envelope.correlation_id,
            )
            await source.commit(message)
            if direction == "outbound":
                # OMN-17201: only the outbound leg's health is in question --
                # inbound publishes to the local broker, which is not the
                # surface an authorization denial appears on.
                self._egress_health = record_delivery(
                    self._egress_health, now=datetime.now(UTC)
                )
                publish_egress_health(self._egress_health, self._egress_health_path)
            logger.info(
                "Gateway delivery acknowledged envelope_id=%s direction=%s "
                "source_topic=%s source_partition=%s source_offset=%s",
                envelope.envelope_id,
                direction,
                message.topic,
                message.partition,
                message.offset,
            )
        except asyncio.CancelledError:
            raise
        except GatewayEgressDeniedError as denial:
            # OMN-17201: the destination broker ANSWERED, with a verdict about
            # (topic, principal). Redelivery re-derives the same destination
            # topic and is refused identically -- measured live as attempt=7
            # delay_seconds=30.0 with outbound TOTAL-LAG at 523 and the
            # container reporting healthy. Quarantine on the same path the
            # OMN-17382 refusal takes, and COUNT it: a leg that drains its lag
            # entirely into the dead letter queue must stop reading healthy.
            self._egress_health = record_denial(
                self._egress_health,
                topic=denial.topic,
                tenant_id=denial.tenant_id,
                principal_id=denial.principal_id,
                now=datetime.now(UTC),
            )
            publish_egress_health(self._egress_health, self._egress_health_path)
            quarantined = await self._quarantine_undecodable_message(
                direction,
                source,
                message,
                denial,
                classification="egress-denied",
                context={
                    "denied_topic": denial.topic,
                    "denied_tenant_id": denial.tenant_id,
                    "denied_principal_id": denial.principal_id,
                },
            )
            if not quarantined:
                raise RuntimeError(
                    "gateway quarantine was not durable; retaining source offset"
                ) from denial
            return
        except GatewayRecordRefusedError as refusal:
            # OMN-17382: a per-record trust-boundary refusal is PERMANENT for
            # this offset -- redelivery re-reads the same bytes and reaches the
            # same verdict. Nacking it seeks back and re-crashes forever: 925
            # consecutive retries over 7h45m with 177 real records stuck
            # behind one foreign-tenant probe record, and again at reconnect
            # attempt 295 on 2026-09-05, with the container healthy the whole
            # time. Quarantine on the same path an undecodable record takes.
            #
            # This is deliberately NOT a widening of the catch below. Only
            # GatewayRecordRefusedError lands here; a broker timeout, a
            # connection or SASL-handshake failure, or a serialization bug is
            # transient or global and still nacks and raises, because
            # committing past THOSE is data loss. A per-topic authorization
            # DENIAL is not one of those -- it is the subclass handled just
            # above (OMN-17201).
            quarantined = await self._quarantine_undecodable_message(
                direction, source, message, refusal, classification="refused"
            )
            if not quarantined:
                raise RuntimeError(
                    "gateway quarantine was not durable; retaining source offset"
                ) from refusal
            return
        except Exception:
            try:
                await source.nack(message)
            except Exception:
                logger.exception(
                    "Gateway source nack failed direction=%s source_topic=%s "
                    "source_partition=%s source_offset=%s",
                    direction,
                    message.topic,
                    message.partition,
                    message.offset,
                )
            raise

    async def _quarantine_undecodable_message(
        self,
        direction: Literal["outbound", "inbound"],
        source: ProtocolGatewayConsumer,
        message: ModelTransportMessage,
        error: Exception,
        classification: str = "undecodable",
        context: Mapping[str, str] | None = None,
    ) -> bool:
        """Dead-letter a permanently-undeliverable record before committing it.

        Three callers, one path, because the three failure classes are the same
        shape: a record that cannot decode, a record this gateway refuses to
        carry, and a record the DESTINATION broker refuses to authorize
        (OMN-17201) all produce the identical verdict on every redelivery, so
        seeking back to their offset is an infinite loop rather than a retry.
        ``classification`` distinguishes them in the log line and in the DLQ
        payload -- the operator reading it needs to know whether the bytes were
        malformed, the tenant binding was wrong, or an ACL is missing on the
        far side, because those have three different owners.

        Commit failure still propagates (uncaught): that is a broker-level
        fault, a different failure class already handled by the existing
        reconnect-supervision loop in ``runtime/gateway_forwarder.py``.
        """
        logger.error(
            "Gateway %s record quarantined direction=%s source_topic=%s "
            "source_partition=%s source_offset=%s error_type=%s error=%s%s",
            classification,
            direction,
            message.topic,
            message.partition,
            message.offset,
            type(error).__name__,
            sanitize_error_message(error),
            "".join(
                f" {key}={value}" for key, value in sorted((context or {}).items())
            ),
        )
        sender = getattr(
            source,
            "send",
            None if self._dead_letter is None else self._dead_letter.publish,
        )
        if callable(sender) and not is_dlq_topic(message.topic):
            # OMN-18084: a record consumed FROM a dead-letter sink resolves back
            # to its own topic, so quarantining it here would republish it onto
            # the topic it came from. The structured log above is the evidence.
            dlq_topic = get_dlq_topic_for_original(message.topic)
            if dlq_topic is not None:
                try:
                    await sender(
                        dlq_topic,
                        message.key,
                        _build_quarantine_payload(
                            direction=direction,
                            message=message,
                            error=error,
                            classification=classification,
                            context=context,
                        ),
                        {"original_topic": message.topic.encode("utf-8")},
                    )
                except Exception:
                    logger.exception(
                        "Gateway quarantine DLQ publish failed direction=%s "
                        "source_topic=%s source_partition=%s source_offset=%s",
                        direction,
                        message.topic,
                        message.partition,
                        message.offset,
                    )
                    return False
                await source.commit(message)
                return True
        logger.error(
            "Gateway quarantine could not durably dead-letter direction=%s "
            "source_topic=%s source_partition=%s source_offset=%s; retaining offset",
            direction,
            message.topic,
            message.partition,
            message.offset,
        )
        return False

    async def _run_direction(
        self,
        direction: Literal["outbound", "inbound"],
        source: ProtocolGatewayConsumer,
    ) -> None:
        try:
            while True:
                messages = await source.poll(
                    max_messages=(
                        self._config.https_ingest.max_batch_records
                        if direction == "outbound" and self._config.https_ingest
                        else 1
                    ),
                    timeout_ms=self._poll_timeout_ms,
                )
                self._last_progress_monotonic[direction] = time.monotonic()
                await self.deliver_messages(direction, source, messages)
                self._last_progress_monotonic[direction] = time.monotonic()
        except asyncio.CancelledError:
            if direction in self._watchdog_recovering:
                # Watchdog-initiated: ``_recover_stalled_direction`` cancelled
                # this task on purpose to swap in a fresh consumer. Return
                # cleanly rather than re-raise so this completion registers
                # as ordinary bookkeeping to ``wait()``, never a propagated
                # CancelledError (OMN-15748).
                return
            raise

    async def _run_watchdog_loop(self) -> None:
        """Detect a stalled direction independent of task exceptions.

        Two triggers, either sufficient: (1) no poll/deliver progress for
        ``_watchdog_stale_seconds`` -- catches a task alive but hung inside a
        stuck ``poll()`` (the live-observed 2026-08-09T10:03:07Z mechanism:
        aiokafka's client-side idle-eviction fires a clean LeaveGroup with no
        exception, then ``ensure_active_group`` refuses to rejoin while the
        idle clock stays past threshold -- which it does forever once the
        underlying poll never returns); (2) two consecutive lost-membership
        probes -- catches membership silently lost even while poll keeps
        returning. Recovery force-recreates just the affected direction's
        transport (a fresh client instance re-joins the group from zero) and
        publishes a DEGRADED status; a later tick with progress republishes
        recovery.
        """
        while True:
            await asyncio.sleep(self._watchdog_tick_seconds)
            now = time.monotonic()
            for direction in _DIRECTIONS:
                source = self._direction_sources[direction]
                elapsed = now - self._last_progress_monotonic.get(direction, now)
                membership_lost = self._probe_membership_lost(source)
                if membership_lost:
                    membership_lost = not await pull_consumer_served_by_peer(source)
                self._membership_lost_streak[direction] = (
                    self._membership_lost_streak.get(direction, 0) + 1
                    if membership_lost
                    else 0
                )
                stale_by_time = elapsed >= self._watchdog_stale_seconds
                stale_by_membership = self._membership_lost_streak[direction] >= 2
                if stale_by_time or stale_by_membership:
                    await self._recover_stalled_direction(
                        direction,
                        elapsed_seconds=elapsed,
                        membership_lost=membership_lost,
                    )
                elif direction in self._watchdog_degraded:
                    await self._mark_direction_recovered(direction)

    @staticmethod
    def _probe_membership_lost(source: ProtocolGatewayConsumer) -> bool:
        prober = getattr(source, "has_group_membership", None)
        if not callable(prober):
            return False
        try:
            return not bool(prober())
        except Exception:  # noqa: BLE001 — boundary: probe failure counts as lost, fail closed
            return True

    async def _recover_stalled_direction(
        self,
        direction: Literal["outbound", "inbound"],
        *,
        elapsed_seconds: float,
        membership_lost: bool,
    ) -> None:
        logger.warning(
            "Gateway %s delivery loop stalled elapsed_seconds=%.1f "
            "membership_lost=%s; forcing recreate + rejoin",
            direction,
            elapsed_seconds,
            membership_lost,
        )
        stale_task = self._direction_tasks.get(direction)
        if stale_task is not None and not stale_task.done():
            self._watchdog_recovering.add(direction)
            try:
                stale_task.cancel()
                await asyncio.gather(stale_task, return_exceptions=True)
            finally:
                self._watchdog_recovering.discard(direction)

        source = self._direction_sources[direction]
        # Consumer-scoped recreate ONLY -- never close()/start(), which would
        # also stop the producer this same transport instance may serve for
        # the OTHER direction's forward-publish and status/heartbeat publish
        # (OMN-15748).
        restarter = getattr(source, "restart_consumer", None)
        if callable(restarter):
            try:
                await restarter()
            except Exception:
                logger.exception(
                    "Gateway %s transport recreate failed; will retry next "
                    "watchdog tick",
                    direction,
                )
                return

        self._last_progress_monotonic[direction] = time.monotonic()
        self._membership_lost_streak[direction] = 0
        new_task = self._spawn_direction_task(direction)
        self._tasks = [new_task if t is stale_task else t for t in self._tasks]
        if direction not in self._watchdog_degraded:
            self._watchdog_degraded.add(direction)
            await self._publish_watchdog_status(
                "degraded",
                detail=(
                    f"{direction} delivery loop membership-loss recovery "
                    f"elapsed_seconds={elapsed_seconds:.1f} "
                    f"membership_lost={membership_lost}"
                ),
            )

    async def _mark_direction_recovered(
        self, direction: Literal["outbound", "inbound"]
    ) -> None:
        self._watchdog_degraded.discard(direction)
        await self._publish_watchdog_status(
            "active", detail=f"{direction} delivery loop recovered"
        )

    async def _publish_watchdog_status(
        self, status: Literal["active", "degraded"], *, detail: str
    ) -> None:
        """Best-effort status publish -- must never itself take down the watchdog."""
        try:
            await self._forwarder.publish_status(status, detail=detail)
        except Exception:
            logger.exception("Gateway watchdog %s status publish failed", status)

    async def _run_cleanup_loop(self) -> None:
        cleanup_interval_seconds = min(self._retention_seconds / 4, 3_600)
        while True:
            await asyncio.sleep(cleanup_interval_seconds)
            removed = await self._idempotency_store.cleanup_expired(
                self._retention_seconds
            )
            if removed:
                logger.info("Gateway dedupe cleanup removed=%d", removed)

    @property
    def _retention_seconds(self) -> int:
        return self._config.dedupe_retention_hours * 60 * 60


__all__ = ["NodeGatewayDelivery"]

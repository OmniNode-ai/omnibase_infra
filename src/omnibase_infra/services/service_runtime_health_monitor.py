# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runtime health monitor service.

Runs every ``check_interval_seconds`` (default: 300) inside the runtime
container and checks:

1. **Consumer group coverage** — for every topic declared as a ``subscribe``
   target in any discovered contract, verifies that a non-empty consumer group
   exists on the broker.
2. **Discovery errors** — if ``discover_contracts()`` found errors, the
   dimension is DEGRADED.
3. **Topic coverage** — every subscribe topic should have at least one
   non-empty consumer group.

Results are emitted to ``onex.evt.omnibase-infra.runtime-health-check.v1``.

The service is intentionally **best-effort**: any failure during a check
cycle is logged and the next cycle proceeds normally.

.. versionadded:: 0.39.0
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import cache, partial
from importlib import import_module
from inspect import isclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Self
from uuid import UUID

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.enums import EnumConsumerGroupPurpose
from omnibase_infra.enums.enum_attach_reading import EnumAttachReading
from omnibase_infra.enums.enum_infra_transport_type import EnumInfraTransportType
from omnibase_infra.enums.enum_reading_source import EnumReadingSource
from omnibase_infra.errors import (
    InfraConnectionError,
    ModelInfraErrorContext,
    ProtocolConfigurationError,
)
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers import lazy_start_projection_deferral as deferral
from omnibase_infra.handlers import projection_noop_classification as noop
from omnibase_infra.handlers.kafka_idle_topic_watches import idle_watched_topics
from omnibase_infra.models import ModelNodeIdentity
from omnibase_infra.models.health.model_attach_read_failure import (
    ModelAttachReadFailure,
)
from omnibase_infra.models.health.model_broker_group import ModelBrokerGroup
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_result import (
    ModelConsumerAttachVerdictComputeResult,
)
from omnibase_infra.models.health.model_consumer_sync_status import (
    ModelConsumerSyncStatus,
)
from omnibase_infra.models.health.model_dispatch_deadline_status import (
    ModelDispatchDeadlineStatus,
)
from omnibase_infra.models.health.model_expected_group import ModelExpectedGroup
from omnibase_infra.models.health.model_malformed_entry import ModelMalformedEntry
from omnibase_infra.models.health.model_runtime_health_check_event import (
    ModelRuntimeHealthCheckEvent,
)
from omnibase_infra.models.health.model_runtime_health_dimension import (
    ModelRuntimeHealthDimension,
)
from omnibase_infra.protocols import ProtocolTopicRegistry
from omnibase_infra.protocols.protocol_auto_wiring_manifest_like import (
    ProtocolAutoWiringManifestLike,
)
from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
    ProtocolConsumerAttachVerdict,
)
from omnibase_infra.protocols.protocol_consumer_sync_source import (
    ProtocolConsumerSyncSource,
)
from omnibase_infra.protocols.protocol_dispatch_deadline_source import (
    ProtocolDispatchDeadlineSource,
)
from omnibase_infra.runtime.contract_loaders.handler_routing_loader import (
    load_handler_class_info_from_contract,
)
from omnibase_infra.runtime.health.projection_apply_flow import (
    describe_projection_delta_dropped,
    evaluate_projection_apply_flow,
    projection_apply_divergence_status,
    projection_delta_dropped_status,
)
from omnibase_infra.runtime.health.projection_liveness import (
    describe_dlq_saturation,
    describe_projection_write_path,
    dlq_saturation_status,
    evaluate_projection_liveness,
    select_kernel_nonwriting_projections,
    select_nonprojection_group_infixes,
    select_projection_contracts,
    select_projection_group_suffixes,
)
from omnibase_infra.runtime.health.runtime_lane_identity import (
    resolve_runtime_lane,
)
from omnibase_infra.runtime.observability import get_consumer_flow_counters
from omnibase_infra.runtime.observability.projection_apply_counters import (
    get_projection_apply_counters,
)
from omnibase_infra.runtime.projection_dispatch_ledger import (
    projections_with_no_live_dispatcher,
)
from omnibase_infra.topics import topic_keys
from omnibase_infra.utils import apply_instance_discriminator, compute_consumer_group_id
from omnibase_infra.utils.correlation import generate_correlation_id

if TYPE_CHECKING:
    from omnibase_infra.models.health.model_projection_contract_ref import (
        ModelProjectionContractRef,
    )
    from omnibase_infra.protocols.protocol_event_bus_like import ProtocolEventBusLike

logger = logging.getLogger(__name__)


@cache
def load_consumer_attach_verdict() -> ProtocolConsumerAttachVerdict:
    """The node's verdict, built and tried once per process; an error is not kept."""
    contract = (
        Path(__file__).resolve().parents[1]
        / "nodes/node_consumer_attach_verdict_compute/contract.yaml"
    )
    try:
        (route,) = load_handler_class_info_from_contract(contract)
        cls = getattr(import_module(route["handler_module"]), route["handler_class"])
        if not isclass(cls):
            raise TypeError("expected class")
        instance = cls()
        result = instance.handle(ModelConsumerAttachVerdictComputeRequest())
        if not isinstance(result, ModelConsumerAttachVerdictComputeResult):
            raise TypeError("invalid consumer attach trial result")
        return instance
    except Exception as exc:
        raise ProtocolConfigurationError(
            f"Cannot load {contract}: {exc}",
            context=ModelInfraErrorContext.with_correlation(
                transport_type=EnumInfraTransportType.FILESYSTEM,
                operation="load_consumer_attach_verdict",
                target_name=str(contract),
            ),
        ) from exc


def effective_topic_group_id(
    base_group_id: str, topic: str, instance_id: str | None
) -> str:
    """The id a bus of ``instance_id`` subscribes ``base_group_id`` on ``topic`` with."""
    from omnibase_infra.event_bus.event_bus_kafka import limit_group_id

    return limit_group_id(
        apply_instance_discriminator(base_group_id, instance_id),
        f".__t.{topic}",
        f"{base_group_id}|{instance_id or ''}|{topic}",
    )


def _discover_contracts() -> ProtocolAutoWiringManifestLike:
    """Module-level shim — allows tests to patch without lazy-import complications.

    The return type is declared as ``ProtocolAutoWiringManifestLike`` to avoid a
    circular import of ``ModelAutoWiringManifest`` at module parse time while
    still providing accurate type information to callers.
    """
    # OMN-21629: this returns the UNFILTERED manifest. The runtime-profile
    # ownership filter runs exactly once, in _filter_manifest_for_runtime_profile.
    # This shim used to filter as well, so the monitor filtered twice. That was
    # harmless while the filter was idempotent; OMN-19513 made it refuse an
    # ONEX_RUNTIME_NODE_EXCLUSION naming a contract the manifest lacks, and the
    # second pass always lacks the contract the first pass excluded. On the dev
    # lane (exclusion projection_claude_hook_events) every check then reported
    # discovery_errors CRITICAL ("discover_contracts() raised: RuntimeHostError")
    # while startup, which filters once, wired cleanly.
    from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts

    # Why: Runtime validation guarantees the returned value matches the contract.
    return discover_contracts()  # type: ignore[return-value]


def _filter_manifest_for_runtime_profile(
    manifest: ProtocolAutoWiringManifestLike,
) -> ProtocolAutoWiringManifestLike:
    """Apply the same runtime-profile ownership filter used by service startup."""
    from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
        ModelAutoWiringManifest,
    )
    from omnibase_infra.runtime.auto_wiring.profile_ownership import (
        filter_manifest_for_runtime_profile,
    )
    from omnibase_infra.runtime.runtime_profile import resolve_runtime_profile_name

    if not isinstance(manifest, ModelAutoWiringManifest):
        return manifest

    # OMN-17985: the ONE validated read of RUNTIME_PROFILE for an ownership
    # decision. Unset and blank still resolve to "main" -- consolidating adds
    # the registry check, it does not move the ownership default. An
    # unregistered role name is refused here rather than filtered against a
    # list no contract declares, which would empty the manifest and be
    # reported as a finding about the fleet.
    ownership_result = filter_manifest_for_runtime_profile(
        manifest=manifest,
        runtime_profile=resolve_runtime_profile_name(),
    )
    if ownership_result.skipped_contracts:
        logger.debug(
            "Runtime health monitor profile ownership: profile=%s owned=%d skipped=%d",
            ownership_result.runtime_profile,
            ownership_result.manifest.total_discovered,
            len(ownership_result.skipped_contracts),
        )
    return ownership_result.manifest


def _discover_contracts_for_runtime_profile() -> ProtocolAutoWiringManifestLike:
    """Discover and profile-filter, as one synchronous unit to hand to a thread.

    BOTH NAMES ARE RESOLVED THROUGH THIS MODULE'S GLOBALS at call time, which
    is what keeps the two existing patch points working: every test of this
    monitor patches ``_discover_contracts`` and most patch
    ``_filter_manifest_for_runtime_profile`` as well, and a version of this
    that closed over either one would silently run the real scan under them.
    """
    return _filter_manifest_for_runtime_profile(_discover_contracts())


class ConsumerGroupSnapshot(NamedTuple):
    """Minimal consumer group state used by runtime health checks."""

    group_id: str
    state: str


def _consumer_group_state_name(state: object) -> str:
    """Normalize confluent-kafka consumer group states to plain uppercase names."""
    enum_name = getattr(state, "name", None)
    raw = str(enum_name if enum_name else state)
    return raw.rsplit(".", maxsplit=1)[-1].upper()


def _list_consumer_group_snapshots(
    bootstrap_servers: str, request_timeout_ms: int
) -> list[ConsumerGroupSnapshot]:
    """List consumer groups via confluent-kafka without decoding member metadata.

    aiokafka's ``describe_consumer_groups`` path decodes Redpanda member
    metadata as UTF-8 and can raise ``UnicodeDecodeError`` on valid binary
    payloads. The confluent client exposes group state from list metadata, which
    is sufficient for health coverage and avoids the brittle member decode path.
    """
    from confluent_kafka.admin import AdminClient

    from omnibase_infra.event_bus.kafka_auth import (
        build_confluent_auth_config_from_env,
    )

    timeout_seconds = max(request_timeout_ms / 1000.0, 1.0)
    # OMN-18012: the aiokafka data plane in this same container authenticates
    # from KAFKA_SECURITY_PROTOCOL/KAFKA_SASL_* while this admin client opened
    # PLAINTEXT, so consumer_coverage failed every cycle on a SASL lane and the
    # container was marked unhealthy. Same resolver, confluent projection: the
    # spread is empty on a PLAINTEXT lane.
    admin = AdminClient(
        {
            "bootstrap.servers": bootstrap_servers,
            "socket.timeout.ms": request_timeout_ms,
            "request.timeout.ms": request_timeout_ms,
            **build_confluent_auth_config_from_env(),
        }
    )
    result = admin.list_consumer_groups(request_timeout=timeout_seconds).result(
        timeout=timeout_seconds + 1.0
    )

    errors = getattr(result, "errors", None) or []
    if errors:
        context = ModelInfraErrorContext.with_correlation(
            transport_type=EnumInfraTransportType.KAFKA,
            operation="list_consumer_groups",
        )
        raise InfraConnectionError(
            f"list_consumer_groups returned {len(errors)} error(s)",
            context=context,
        )

    snapshots: list[ConsumerGroupSnapshot] = []
    for group in getattr(result, "valid", None) or []:
        group_id = str(getattr(group, "group_id", ""))
        if not group_id:
            continue
        snapshots.append(
            ConsumerGroupSnapshot(
                group_id=group_id,
                state=_consumer_group_state_name(getattr(group, "state", "UNKNOWN")),
            )
        )
    return snapshots


def _expected_consumer_groups_from_manifest(
    manifest: ProtocolAutoWiringManifestLike,
    *,
    environment: str,
    instance_id: str | None,
) -> list[ModelExpectedGroup]:
    """Derive the exact Kafka group IDs runtime wiring should create.

    Runtime auto-wiring subscribes each contract topic with a node identity based
    group and ``EventBusKafka`` scopes it per instance and topic. The health
    monitor must compare against that exact shape; topic substring matching
    lets unrelated groups mask missing runtime consumers. ``environment`` and
    ``instance_id`` are the resolved values the runtime subscribes with.
    """
    expected: list[ModelExpectedGroup] = []
    contracts = getattr(manifest, "contracts", ())
    for contract in contracts:
        event_bus = getattr(contract, "event_bus", None)
        if event_bus is None:
            continue
        topics = tuple(getattr(event_bus, "subscribe_topics", ()) or ())
        if not topics:
            continue

        node_name = str(getattr(contract, "name", "unknown"))
        identity = ModelNodeIdentity(
            env=environment,
            service=str(getattr(contract, "package_name", "unknown")),
            node_name=node_name,
            version=str(getattr(contract, "contract_version", "0.0.0")),
        )
        base_group_id = compute_consumer_group_id(
            identity, EnumConsumerGroupPurpose.CONSUME
        )
        for topic in topics:
            topic_str = str(topic)
            expected.append(
                ModelExpectedGroup(
                    contract=node_name,
                    topic=topic_str,
                    base_group=base_group_id,
                    effective_group=effective_topic_group_id(
                        base_group_id, topic_str, instance_id
                    ),
                )
            )
    return expected


def _live_consumer_groups(
    event_bus: ProtocolEventBusLike | None,
    manifest_groups: Sequence[ModelExpectedGroup],
) -> tuple[EnumAttachReading, list[ModelExpectedGroup], list[ModelMalformedEntry]]:
    """Read the runtime event bus's live registry.

    ``discover_contracts()`` sees every installed contract, including contracts
    skipped by auto-wiring because they lack handler routing or are superseded by
    dedicated runtime wiring. The event bus registry is the authoritative source
    for subscriptions that this runtime actually attempted to start. It names no
    contract, so the manifest's groups are a table to look the name up in; a base
    group and topic with no single name there is marked as not known.
    """
    get_consumer_groups = getattr(event_bus, "get_consumer_groups", None)
    if not callable(get_consumer_groups):
        return EnumAttachReading.NOT_AVAILABLE, [], []

    groups = get_consumer_groups()
    if inspect.isawaitable(groups):
        close = getattr(groups, "close", None)
        if callable(close):
            close()
        return EnumAttachReading.NOT_AVAILABLE, [], []
    entries = list(groups.items()) if isinstance(groups, Mapping) else [(groups, None)]

    owners: dict[tuple[str, str], set[str]] = {}
    for group in manifest_groups:
        owners.setdefault((group.base_group, group.topic), set()).add(group.contract)

    live: list[ModelExpectedGroup] = []
    malformed: list[ModelMalformedEntry] = []
    for index, (key, effective_group_id) in enumerate(entries):
        if not (
            isinstance(key, tuple)
            and len(key) == 2
            and all(isinstance(part, str) for part in key)
            and isinstance(effective_group_id, str)
            and effective_group_id
        ):
            malformed.append(
                ModelMalformedEntry(
                    source=EnumReadingSource.LIVE,
                    index=index,
                    identity=None,
                    detail="live registry entry is not (topic, group) -> group id",
                )
            )
            continue
        topic, base_group_id = key
        names = owners.get((base_group_id, topic), set())
        live.append(
            ModelExpectedGroup(
                contract=next(iter(names)) if len(names) == 1 else base_group_id,
                topic=topic,
                base_group=base_group_id,
                effective_group=effective_group_id,
                contract_known=len(names) == 1,
            )
        )
    return EnumAttachReading.ANSWERED, live, malformed


def _attempted[T](
    source: str,
    read: Callable[[], T],
    passthrough: tuple[type[Exception], ...] = (),
) -> tuple[T | None, ModelAttachReadFailure | None]:
    """Take one reading; a raise is logged with its type and text, and recorded.

    A health service must not die reporting on something else.
    """
    try:
        return read(), None
    except passthrough:
        raise
    except Exception as error:
        logger.exception(
            "Runtime health: %s reading failed: %s: %s",
            source,
            type(error).__name__,
            error,
        )
        return None, ModelAttachReadFailure(
            error_type=type(error).__name__, error_text=str(error)
        )


def _sync_reading(
    event_bus: object | None,
) -> tuple[
    EnumAttachReading,
    tuple[ModelConsumerSyncStatus, ...],
    ModelAttachReadFailure | None,
    list[ModelMalformedEntry],
]:
    """Read the consumer-group sync statuses of whatever bus the kernel wired."""
    if not isinstance(event_bus, ProtocolConsumerSyncSource):
        return EnumAttachReading.NOT_AVAILABLE, (), None, []
    entries, failure = _attempted(
        "consumer_sync", lambda: tuple(event_bus.consumer_sync_statuses())
    )
    if entries is None:
        return EnumAttachReading.FAILED, (), failure, []
    statuses = tuple(e for e in entries if isinstance(e, ModelConsumerSyncStatus))
    malformed = [
        ModelMalformedEntry(
            source=EnumReadingSource.SYNC,
            index=index,
            identity=None,
            detail=f"sync entry is a {type(entry).__name__}",
        )
        for index, entry in enumerate(entries)
        if not isinstance(entry, ModelConsumerSyncStatus)
    ]
    return EnumAttachReading.ANSWERED, statuses, None, malformed


def _deadline_reading(
    event_bus: object | None,
) -> tuple[
    EnumAttachReading,
    ModelDispatchDeadlineStatus | None,
    ModelAttachReadFailure | None,
    list[ModelMalformedEntry],
]:
    """Read the abandoned-dispatch status of whatever bus the kernel wired."""
    if not isinstance(event_bus, ProtocolDispatchDeadlineSource):
        return EnumAttachReading.NOT_AVAILABLE, None, None, []
    status, failure = _attempted(
        "dispatch_deadline", event_bus.dispatch_deadline_status
    )
    if failure is not None:
        return EnumAttachReading.FAILED, None, failure, []
    if isinstance(status, ModelDispatchDeadlineStatus):
        return EnumAttachReading.ANSWERED, status, None, []
    entry = ModelMalformedEntry(
        source=EnumReadingSource.DEADLINE,
        index=0,
        identity=None,
        detail=f"deadline status is a {type(status).__name__}",
    )
    return EnumAttachReading.ANSWERED, None, None, [entry]


_HealthStatus = Literal["HEALTHY", "DEGRADED", "CRITICAL"]

_DEFAULT_CHECK_INTERVAL: float = 300.0  # 5 minutes
_DEFAULT_BOOT_GRACE: float = 120.0  # 2 minutes — covers typical topic provisioning time
_KAFKA_ADMIN_TIMEOUT_MS: int = 5_000


# Cap on how many failing entry points are named in the discovery_errors detail.
# The detail string is served on every /health response and shipped in every
# health event; a runaway discovery failure must not turn it into a log dump.
_MAX_NAMED_DISCOVERY_ERRORS = 8


def _describe_discovery_errors(
    manifest: ProtocolAutoWiringManifestLike, error_count: int
) -> str:
    """Build the discovery_errors detail, naming the failing entry points.

    OMN-15217: the pre-existing detail was ``"4 contract(s) failed to load"`` —
    a count with no identities, which forced every investigation to go back to
    raw container logs to learn *which* contracts failed (and the boot-time
    ``Failed to load entry point`` lines roll out of the log buffer long before
    anyone looks). Naming them here makes the health surface itself
    self-diagnosing.

    ``ProtocolAutoWiringManifestLike`` only guarantees the counts, so the error
    tuple is read defensively: any manifest that does not expose it degrades to
    the original count-only detail rather than raising inside a health check.
    """
    errors = getattr(manifest, "errors", None)
    names: list[str] = []
    if isinstance(errors, Sequence) and not isinstance(errors, str | bytes):
        for error in errors[:_MAX_NAMED_DISCOVERY_ERRORS]:
            entry_point = getattr(error, "entry_point_name", None)
            if entry_point:
                names.append(str(entry_point))

    base = f"{error_count} contract(s) failed to load"
    if not names:
        return base
    listed = ", ".join(names)
    remaining = error_count - len(names)
    if remaining > 0:
        listed = f"{listed}, +{remaining} more"
    return f"{base}: {listed}"


class ServiceRuntimeHealthMonitor:
    """Periodic runtime health monitor.

    Usage::

        monitor = ServiceRuntimeHealthMonitor(
            event_bus=bus,
            bootstrap_servers="redpanda:9092",
            check_interval_seconds=300.0,
            attach_verdict=handler,
            environment="dev",
            instance_id=None,
        )
        await monitor.start()
        ...
        await monitor.stop()
    """

    @classmethod
    async def start_for_runtime(
        cls,
        *,
        event_bus: ProtocolEventBusLike | None,
        check_interval_seconds: float,
        boot_grace_seconds: float,
        attach_verdict: ProtocolConsumerAttachVerdict,
        environment: str,
        correlation_id: UUID,
    ) -> Self:
        """Build and start the monitor of a booting runtime.

        The instance id is the one a bus of the default config subscribes with;
        a value that config refuses raises here, before anything starts.
        """
        monitor = cls(
            event_bus=event_bus,
            check_interval_seconds=check_interval_seconds,
            boot_grace_seconds=boot_grace_seconds,
            attach_verdict=attach_verdict,
            environment=environment,
            instance_id=ModelKafkaEventBusConfig.default().instance_id,
        )
        await monitor.start()
        logger.info(
            "ServiceRuntimeHealthMonitor started (interval=%ds, correlation_id=%s)",
            int(check_interval_seconds),
            correlation_id,
        )
        return monitor

    def __init__(
        self,
        event_bus: ProtocolEventBusLike | None = None,
        bootstrap_servers: str | None = None,
        check_interval_seconds: float = _DEFAULT_CHECK_INTERVAL,
        topic_registry: ProtocolTopicRegistry | None = None,
        boot_grace_seconds: float = _DEFAULT_BOOT_GRACE,
        *,
        attach_verdict: ProtocolConsumerAttachVerdict,
        environment: str,
        instance_id: str | None,
    ) -> None:
        """Initialize the health monitor.

        Args:
            event_bus: Optional event bus for emitting health events.
            bootstrap_servers: Kafka bootstrap servers string. Defaults to
                ``KAFKA_BOOTSTRAP_SERVERS`` env var.
            check_interval_seconds: How often to run a full check.
            topic_registry: Optional topic registry. Defaults to
                ``ServiceTopicRegistry.from_defaults()``.
            boot_grace_seconds: Seconds to suppress event emission after the
                monitor starts, protecting boot from not-yet-provisioned topics.
            attach_verdict: Grades the consumer attach readings of a cycle.
            environment: The environment the runtime subscribes with.
            instance_id: The instance discriminator the runtime subscribes with.
        """
        if check_interval_seconds <= 0:
            raise ValueError(
                f"check_interval_seconds must be positive, got {check_interval_seconds}"
            )
        if not math.isfinite(boot_grace_seconds) or boot_grace_seconds < 0:
            raise ValueError(
                "boot_grace_seconds must be finite and non-negative, "
                f"got {boot_grace_seconds}"
            )

        if topic_registry is None:
            from omnibase_infra.topics.service_topic_registry import (
                ServiceTopicRegistry,
            )

            topic_registry = ServiceTopicRegistry.from_defaults()

        self._health_topic = topic_registry.resolve(topic_keys.RUNTIME_HEALTH_CHECK)
        self._event_bus = event_bus
        self._attach_verdict = attach_verdict
        self._environment = environment
        self._instance_id = instance_id
        # Only fall back to env var when caller passes None (not when they pass "").
        if bootstrap_servers is None:
            self._bootstrap_servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "")
        else:
            self._bootstrap_servers = bootstrap_servers
        self._check_interval = check_interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._boot_grace_seconds = boot_grace_seconds
        self._started_at: float | None = None
        self._boot_grace_complete_logged = boot_grace_seconds == 0
        # OMN-15217: retain the latest verdict so the HTTP health surface can
        # publish it. Before this the verdict existed only in logs and on the
        # Kafka health topic, so /health reported healthy while the runtime was
        # DEGRADED — see runtime_health_block for the full mask description.
        self._latest_event: ModelRuntimeHealthCheckEvent | None = None

    async def start(self) -> None:
        """Start the background health check loop. Idempotent.

        The first full health check is intentionally deferred to the background
        loop. Contract discovery and Kafka group inspection are expensive on the
        full runtime image; running them synchronously here delays health-server
        binding and can make a healthy runtime appear stuck in Docker
        ``starting``.
        """
        if self._running:
            return
        self._running = True
        self._started_at = time.monotonic()
        self._boot_grace_complete_logged = self._boot_grace_seconds == 0
        if self._boot_grace_seconds > 0:
            logger.info(
                "ServiceRuntimeHealthMonitor boot grace active for %.1fs",
                self._boot_grace_seconds,
            )
        self._task = asyncio.create_task(self._loop(), name="runtime-health-monitor")
        logger.info(
            "ServiceRuntimeHealthMonitor started (interval=%ds)",
            int(self._check_interval),
        )

    async def stop(self) -> None:
        """Stop the background health check loop. Idempotent."""
        if not self._running:
            return
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                # Expected: task.cancel() raises CancelledError on the awaiter.
                pass
            self._task = None
        logger.info("ServiceRuntimeHealthMonitor stopped")

    @property
    def latest_event(self) -> ModelRuntimeHealthCheckEvent | None:
        """Return the most recent health-check event, or ``None`` before the first cycle.

        ``None`` means "no verdict computed yet" — a distinct state from
        HEALTHY. Consumers that need proof of health must fail closed on
        ``None`` rather than reading absence as green (OMN-15217).
        """
        return self._latest_event

    async def run_once(self) -> ModelRuntimeHealthCheckEvent:
        """Run a single health check cycle and return the event.

        This is the core method used by both the background loop and direct
        one-shot callers (e.g. tests).

        Returns:
            A ``ModelRuntimeHealthCheckEvent`` with the current health state.
        """
        correlation_id = generate_correlation_id()

        # --- Dimension 1: Contract discovery health -------------------------
        contract_count = 0
        discovery_error_count = 0
        subscribe_topics: set[str] = set()
        expected_groups: list[ModelExpectedGroup] = []
        live_reading = EnumAttachReading.NOT_AVAILABLE
        live_groups: list[ModelExpectedGroup] = []
        live_failure: ModelAttachReadFailure | None = None
        malformed: list[ModelMalformedEntry] = []
        idle_topics: frozenset[str] = frozenset()
        # OMN-16994: the contract-declared projection set and the topics that
        # actually have a live subscription. Held outside the try so a discovery
        # failure leaves them at "unobservable" (empty) rather than at a
        # fabricated all-clear.
        projections: tuple[ModelProjectionContractRef, ...] = ()
        # OMN-17562. Bound alongside ``projections`` because discovery raising
        # leaves BOTH halves unresolved, and the liveness evaluation below still
        # runs so the remaining dimensions are reported. An empty tuple is the
        # honest value there: with no manifest, nothing is known to be
        # kernel-nonwriting, and the discovery dimension already carries the
        # failure.
        nonwriting_projections: tuple[ModelProjectionContractRef, ...] = ()
        attached_topics: frozenset[str] = frozenset()
        # OMN-16753. Group-suffix -> projection name, so a flow delta on a
        # topic several projections declare is attributed to the subscription
        # that produced it instead of to the alphabetically last declarer.
        # Empty is the honest value when discovery raised: with no manifest
        # nothing can be attributed, and the saturation half then reports only
        # what a sole-declarer topic proves.
        projection_group_suffixes: dict[str, str] = {}
        # OMN-16753 round 3. The complement: group infixes belonging to
        # consumers that are NOT projections (a reducer, an effect, a
        # forwarder). Their flow on a topic a projection also declares is
        # dropped from the arithmetic rather than counted as unattributable,
        # which is what failed the stability refresh at 915a10446. Empty is the
        # conservative value: nothing excluded, so nothing is silenced.
        nonprojection_group_infixes: dict[str, str] = {}
        try:
            # OFF THE EVENT LOOP (OMN-19373). Contract discovery is a fully
            # synchronous scan: it walks every ``onex.nodes`` entry point,
            # reads and parses the ``contract.yaml`` beside each one, and logs
            # a line per contract. On the .201 runtime that is ~1,000
            # contracts and it takes ABOUT ELEVEN SECONDS. Awaited inline it
            # did not merely make this check slow -- it froze the whole
            # process, because a synchronous call in a coroutine holds the
            # loop until it returns, and this loop is also the one answering
            # the gateway.
            #
            # What that cost, measured on 2026-09-24 against the ``onex-dev``
            # namespace on the staging node (the instance id is denylisted
            # here; it is on OMN-19373 with the rest of the capture):
            # ``onex-api`` publishes a heartbeat command and waits 10.0s for
            # ``gateway-session.v1``. Any heartbeat that
            # arrived inside a sweep could not be answered before the budget
            # expired, so the customer got a 503 while the work was merely
            # late -- in both captured cases runtime-effects published the
            # answer in the very second the sweep ended, after the caller had
            # already abandoned it. 2 of 14 heartbeats over one 3m42s run at
            # the designed 15s cadence; ~1s is the healthy round trip.
            #
            # This check runs every ``check_interval_seconds`` (300s), so the
            # refusal recurred about every five minutes and no client cadence
            # could avoid it. ``asyncio.to_thread`` is the same primitive this
            # very method already uses for the Kafka admin call below; this
            # line was the one blocking call in it that never got it.
            manifest = await asyncio.to_thread(_discover_contracts_for_runtime_profile)
            contract_count = manifest.total_discovered
            discovery_error_count = manifest.total_errors
            subscribe_topics = set(manifest.all_subscribe_topics())
            expected_groups = _expected_consumer_groups_from_manifest(
                manifest,
                environment=self._environment,
                instance_id=self._instance_id,
            )
            # OMN-17562. The kernel withholds the Kafka subscription for a
            # contract EVERY handler entry of which wires a no-op dispatch, so
            # its topics correctly leave the live bus registry. This selector is
            # manifest-derived while ``attached_topics`` is that registry, so
            # keeping those contracts in the attachment scope would report a
            # fleet-wide false outage on ``projection_attachment`` in place of
            # the one this change removed from ``projection_write_path``. The
            # excluded half is resolved back to refs so the write-path leg can
            # still name it and can still detect one that is STILL attached.
            kernel_nonwriting = projections_with_no_live_dispatcher()
            # OMN-21629: a projection whose topics all wait for a first record
            # is deferred to that record (OMN-18087), not unattached. Selecting
            # it made every boot read DEGRADED: 11 of 18 projections on the dev
            # effects runtime, 2026-10-31, each on a watched topic.
            # OMN-26316: the manifest holds every contract the profile owns, the
            # ones a lazy-start lane left dormant included (111 wired at boot and
            # 1179 dormant on the dev lane, 2026-11-24). A dormant contract has no
            # consumer until a first message or request wakes it, so the registry
            # cannot hold one for it: 37 of the 38 projections the dev runtime read
            # as unattached were dormant, which held the container unhealthy. The
            # evaluation below sets apart the ones nothing has reached.
            idle_topics = idle_watched_topics()
            projections = deferral.without_idle(
                select_projection_contracts(
                    manifest, kernel_nonwriting=kernel_nonwriting
                ),
                idle_topics,
            )
            nonwriting_projections = select_kernel_nonwriting_projections(
                manifest, kernel_nonwriting
            )
            projection_group_suffixes = select_projection_group_suffixes(
                manifest, projections
            )
            nonprojection_group_infixes = select_nonprojection_group_infixes(
                manifest, projection_group_suffixes
            )
            # OMN-16994: the live registry names what did subscribe. It is
            # handed to the grading beside the manifest's groups, never in place
            # of them for projections: a contract that never subscribed is
            # absent from the registry and must still be expected.
            live, live_failure = _attempted(
                "live registry",
                partial(_live_consumer_groups, self._event_bus, expected_groups),
            )
            live_reading, live_groups, malformed = live or (
                EnumAttachReading.FAILED,
                [],
                [],
            )
            attached_topics = frozenset(group.topic for group in live_groups)
            if live_groups:
                subscribe_topics = set(attached_topics)

            if discovery_error_count > 0:
                discovery = ModelRuntimeHealthDimension(
                    name="discovery_errors",
                    status="DEGRADED",
                    detail=_describe_discovery_errors(manifest, discovery_error_count),
                )
            else:
                discovery = ModelRuntimeHealthDimension(
                    name="discovery_errors",
                    status="HEALTHY",
                    detail=f"{contract_count} contracts loaded cleanly",
                )
        except Exception as exc:  # noqa: BLE001 — boundary: dimension degrades
            logger.warning(
                "Runtime health: discovery check failed — %s (correlation_id=%s)",
                type(exc).__name__,
                correlation_id,
            )
            discovery = ModelRuntimeHealthDimension(
                name="discovery_errors",
                status="CRITICAL",
                detail=f"discover_contracts() raised: {type(exc).__name__}",
            )

        # --- Broker listing --------------------------------------------------
        broker_reading = EnumAttachReading.NOT_AVAILABLE
        broker_failure: ModelAttachReadFailure | None = None
        broker_client_missing = False
        group_snapshots: list[ConsumerGroupSnapshot] = []

        if self._bootstrap_servers:
            try:
                listed, broker_failure = await asyncio.to_thread(
                    _attempted,
                    "consumer group listing",
                    partial(
                        _list_consumer_group_snapshots,
                        self._bootstrap_servers,
                        _KAFKA_ADMIN_TIMEOUT_MS,
                    ),
                    (ImportError,),
                )
                broker_reading = (
                    EnumAttachReading.ANSWERED
                    if broker_failure is None
                    else EnumAttachReading.FAILED
                )
                group_snapshots = listed or []
            except ImportError:
                broker_client_missing = True

        # --- Projection liveness (OMN-16994) ---------------------------------
        # OMN-16843's deferred AC6. Coverage and attachment measure
        # CONNECTEDNESS; none of them measures whether a projection persists
        # anything. A projection that attaches and quarantines 100% of what it
        # takes reads green on consumer-group state, on lag, and on process
        # health.
        liveness = evaluate_projection_liveness(
            projections=projections,
            attached_topics=attached_topics,
            flow_windows=get_consumer_flow_counters().retained_windows.snapshot(),
            kernel_nonwriting=nonwriting_projections,
            projection_group_suffixes=projection_group_suffixes,
            nonprojection_group_infixes=nonprojection_group_infixes,
        )
        # OMN-16753. The status comes from ``dlq_saturation_status`` rather than
        # being recomputed here, so it cannot disagree with the prose beside it.
        # It is produced in this dimension's own vocabulary, so there is no
        # narrowing step between the two that could regrade a value silently.
        # It is DEGRADED on an unattributable topic as well as on a measured
        # saturation: flow this process cannot attribute is excluded from every
        # ratio, and publishing HEALTHY over that exclusion is a false all-clear
        # on the one dimension that exists to catch a silent total loss.
        after_attachment = [
            ModelRuntimeHealthDimension(
                name="projection_dlq_saturation",
                status=dlq_saturation_status(liveness),
                detail=describe_dlq_saturation(liveness),
            )
        ]
        # --- Dimension 6: Projection write path (OMN-17448/OMN-17562) -------
        # The third way to persist nothing. Dimensions 4 and 5 both read green
        # through it by construction: the topic IS attached (only the dispatch
        # is a no-op), and nothing raises so nothing reaches a DLQ. Measured
        # live on the .201 dev lane 2026-09-01 -- this monitor logged
        # `status=HEALTHY ... projections=13 unattached_projections=0` while
        # node_projection_tenant_registry had no writer on ANY lane and
        # tenant_registry_mirror held 0 rows.
        #
        # OMN-17562 splits the fact the status is taken from. DEGRADED is
        # reserved for the half this process can actually observe AND is
        # actually doing wrong: still SUBSCRIBED while dispatching nothing, so
        # offsets commit over destroyed events. Merely having no in-process
        # dispatcher is a deployment fact -- whether a dedicated writer runs on
        # this lane is a corpus-level claim over the deployment manifests
        # (OMN-17448 AC5) that a kernel process cannot see, and asserting it
        # here would be a permanent DEGRADED no operator action could clear.
        # The names stay on the detail either way.
        after_attachment.append(
            ModelRuntimeHealthDimension(
                name="projection_write_path",
                status=(
                    "DEGRADED"
                    if liveness.nonwriting_attached_projections
                    else "HEALTHY"
                ),
                detail=describe_projection_write_path(liveness),
            )
        )

        # --- Consumer group sync (OMN-18640 AC1) -----------------------------
        # Coverage reads BROKER-side and PROCESS-side state; neither reads
        # whether this runtime's own consumers are still fetching. On
        # 2026-09-19 a dev-lane consumer wedged for fifty minutes while its
        # group reported Stable with its partition assigned. The set is scoped
        # by construction: one supervisor per (topic, group) this process polls.
        sync_reading, sync_groups, sync_failure, sync_malformed = _sync_reading(
            self._event_bus
        )
        # --- Abandoned dispatches (OMN-19355) --------------------------------
        # A handler that never returns no longer stops its group from fetching,
        # so the parked handler is invisible to the sync reading above.
        deadline_reading, deadline_status, deadline_failure, deadline_malformed = (
            _deadline_reading(self._event_bus)
        )

        # --- Dimensions 8 and 9: Projection flow invariants (OMN-18910) -----
        # Every dimension above answers whether a consumer is attached and
        # MOVING. None answers whether it is moving and WRITING, and those
        # come apart: a consumer that refuses a message still commits its
        # offset, a projection that returns without writing still commits its
        # offset, and a cache that drops a delta still consumed it. Lag was
        # zero throughout OMN-18880 (nine hours of total refusal behind three
        # green surfaces), OMN-18905 (a snapshot cache frozen mid-replay while
        # readiness reported every topic bootstrapped) and OMN-18769 (a writer
        # that wrote nothing and raised nothing).
        #
        # The honest claim: this does not prevent any of the three. It
        # shortens detection, which in all three was set by a person happening
        # to look.
        apply_counters = get_projection_apply_counters()
        # This cycle is also the window closer, and deliberately the ONLY one.
        # The first revision closed the apply window on the heartbeat tick,
        # beside the throughput window, which coupled the dimension to
        # introspection being enabled AND to this node holding flow-window
        # carriage. On a lane where neither holds, no window would ever close
        # and both dimensions would sit permanently DEGRADED on their
        # unobserved branch -- a check that cannot pass, which Operating Rule
        # 24's correction is explicit is worse than one that cannot fail,
        # because it stops delivery rather than missing a defect. Closing here
        # means a window exists from the first cycle on any lane that runs
        # this monitor at all.
        try:
            apply_counters.close_window()
        except Exception:  # noqa: BLE001 -- the dimension fails closed below
            logger.warning(
                "Projection apply window could not be closed; the apply-flow "
                "dimensions will report their unobserved outcome rather than "
                "a clean one",
                exc_info=True,
            )
        # OMN-19081. The exemption set comes from the CONTRACT-declared grain
        # each projection registered with at wiring time, not from a literal
        # list in this repository. A copy of a declared fact in the consuming
        # repo fails quietly both ways: a new content-addressed exposure is
        # alarmed on until somebody edits a tuple here, and one wrongly listed
        # here is exempt forever with no evidence behind it.
        apply_flow = evaluate_projection_apply_flow(
            windows=apply_counters.retained_windows(),
            registered_projections=apply_counters.registered_projections(),
            immutable_grain_projections=apply_counters.immutable_grain_projections(),
            grain_unresolved_projections=apply_counters.grain_unresolved_projections(),
        )
        after_deadline = [
            ModelRuntimeHealthDimension(
                name="projection_apply_divergence",
                status=projection_apply_divergence_status(apply_flow),
                detail=noop.describe_named_divergence(apply_flow),
            ),
            ModelRuntimeHealthDimension(
                name="projection_delta_dropped",
                status=projection_delta_dropped_status(apply_flow),
                detail=describe_projection_delta_dropped(apply_flow),
            ),
        ]

        # --- The grade (OMN-28648) -------------------------------------------
        # The node grades; building its request is inside the boundary, so a
        # refused reading ends like a failed node and never leaves the last
        # good event standing.
        aggregate_status: _HealthStatus
        unattached_count = empty_consumer_group_count = uncovered_topic_count = 0
        consumer_group_count = len(group_snapshots)
        try:
            request = ModelConsumerAttachVerdictComputeRequest(
                broker_reading=broker_reading,
                broker_groups=tuple(
                    ModelBrokerGroup(group=g.group_id, state=g.state)
                    for g in group_snapshots
                ),
                broker_failure=broker_failure,
                broker_client_missing=broker_client_missing,
                live_reading=live_reading,
                live_groups=tuple(live_groups),
                live_failure=live_failure,
                expected_groups=tuple(expected_groups),
                projections=projections,
                idle_topics=tuple(sorted(idle_topics)),
                awaiting_first_request=tuple(sorted(deferral.awaiting_first_request())),
                sync_reading=sync_reading,
                sync_groups=sync_groups,
                sync_failure=sync_failure,
                deadline_reading=deadline_reading,
                deadline_status=deadline_status,
                deadline_failure=deadline_failure,
                malformed=(*malformed, *sync_malformed, *deadline_malformed),
                dimensions_before_coverage=(discovery,),
                dimensions_after_attachment=tuple(after_attachment),
                dimensions_after_deadline=tuple(after_deadline),
            )
            verdict = self._attach_verdict.handle(request).grade_consumer_attach
        except Exception as error:
            logger.exception(
                "Runtime health: consumer attach verdict failed (correlation_id=%s)",
                correlation_id,
            )
            dimensions: tuple[ModelRuntimeHealthDimension, ...] = (
                discovery,
                *after_attachment,
                ModelRuntimeHealthDimension(
                    name="consumer_attach_verdict",
                    status="CRITICAL",
                    detail=(
                        f"{type(error).__name__}: {error}; consumer coverage, "
                        "attachment, sync and deadline not judged"
                    ),
                ),
                *after_deadline,
            )
            aggregate_status = "CRITICAL"
        else:
            dimensions = verdict.dimensions
            aggregate_status = verdict.grade.value
            consumer_group_count = verdict.consumer_group_count
            empty_consumer_group_count = verdict.empty_consumer_group_count
            uncovered_topic_count = verdict.uncovered_topic_count
            unattached_count = len(verdict.unattached_projections)
            deferral.log_unattached(
                verdict.unattached_projections, verdict.dormant_projections
            )

        event = ModelRuntimeHealthCheckEvent(
            correlation_id=correlation_id,
            timestamp=datetime.now(UTC),
            status=aggregate_status,
            dimensions=dimensions,
            contract_count=contract_count,
            discovery_error_count=discovery_error_count,
            consumer_group_count=consumer_group_count,
            empty_consumer_group_count=empty_consumer_group_count,
            subscribe_topic_count=len(subscribe_topics),
            uncovered_topic_count=uncovered_topic_count,
            projection_count=liveness.projection_count,
            unattached_projection_count=unattached_count,
            dlq_saturated_projection_count=len(liveness.dlq_saturated_projections),
            nonwriting_projection_count=len(liveness.nonwriting_projections),
            # OMN-18769: the lane this verdict is ABOUT. Absent when the
            # deployment does not name one -- see the field's own note on
            # why that is nullable rather than defaulted.
            lane=resolve_runtime_lane(),
        )

        logger.info(
            "Runtime health check: status=%s contracts=%d errors=%d "
            "consumer_groups=%d empty=%d uncovered_topics=%d "
            "projections=%d unattached_projections=%d dlq_saturated_projections=%d "
            "nonwriting_projections=%d",
            aggregate_status,
            contract_count,
            discovery_error_count,
            consumer_group_count,
            empty_consumer_group_count,
            uncovered_topic_count,
            liveness.projection_count,
            unattached_count,
            len(liveness.dlq_saturated_projections),
            len(liveness.nonwriting_projections),
        )

        if aggregate_status != "HEALTHY":
            for dim in dimensions:
                if dim.status == "CRITICAL":
                    logger.error(
                        "Runtime health CRITICAL dimension=%s status=%s detail=%s",
                        dim.name,
                        dim.status,
                        dim.detail,
                    )
                elif dim.status == "DEGRADED":
                    logger.warning(
                        "Runtime health DEGRADED dimension=%s status=%s detail=%s",
                        dim.name,
                        dim.status,
                        dim.detail,
                    )

        self._latest_event = event

        await self._emit(event)
        return event

    # -- Internal -------------------------------------------------------------

    async def _loop(self) -> None:
        """Background loop that runs health checks at the configured interval."""
        while self._running:
            try:
                await asyncio.sleep(self._check_interval)
                await self.run_once()
            except asyncio.CancelledError:
                break
            except Exception:  # noqa: BLE001 — never crash the loop
                logger.warning(
                    "Runtime health monitor loop iteration failed (will retry in %ds)",
                    int(self._check_interval),
                    exc_info=True,
                )

    async def _emit(self, event: ModelRuntimeHealthCheckEvent) -> None:
        """Emit the health event to the event bus. Best-effort fire-and-forget."""
        if self._event_bus is None:
            return

        # Suppress emit during boot grace window — a not-yet-provisioned health-check
        # topic must not trip the circuit breaker on first boot. (OMN-9552)
        if self._started_at is None:
            self._started_at = time.monotonic()
        elapsed = time.monotonic() - self._started_at
        if elapsed < self._boot_grace_seconds:
            logger.debug(
                "ServiceRuntimeHealthMonitor: suppressing emit during boot grace "
                "(elapsed=%.1fs grace=%.1fs)",
                elapsed,
                self._boot_grace_seconds,
            )
            return
        if not self._boot_grace_complete_logged:
            logger.info("ServiceRuntimeHealthMonitor boot grace complete")
            self._boot_grace_complete_logged = True

        envelope: ModelEventEnvelope[ModelRuntimeHealthCheckEvent] = ModelEventEnvelope(
            payload=event,
            correlation_id=event.correlation_id,
            event_type="runtime-health-check",
            source_tool="ServiceRuntimeHealthMonitor",
            tenant_id=None,
        )
        try:
            await self._event_bus.publish_envelope(
                envelope=envelope,
                topic=self._health_topic,
            )
        except Exception:
            logger.exception(
                "Failed to emit runtime health check event",
                extra={"correlation_id": str(event.correlation_id)},
            )


__all__: list[str] = ["ServiceRuntimeHealthMonitor"]

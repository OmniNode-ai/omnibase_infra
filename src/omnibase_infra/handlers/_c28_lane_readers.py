# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime's own readers of a C28 lane: its bus, its HTTP client, its analytics database (OMN-28024).

The C28 handler takes three readers from the runtime's container and makes no client of its own.
A composition root may register its own reader under each protocol; a runtime that registered
none gets these, built from what the runtime already carries: the Kafka bus the kernel
registered (its bootstrap servers and login, never printed), the shared HTTP client provider
and the analytics database login named in the environment. Every method blocks, and is called
from the worker thread the observer runs in, so each one owns its own short event loop.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import cast
from uuid import UUID

import asyncpg
import httpx
from aiokafka.admin import AIOKafkaAdminClient
from aiokafka.errors import KafkaError
from aiokafka.structs import TopicPartition

from omnibase_core.container import ModelONEXContainer
from omnibase_core.enums import EnumInjectionScope
from omnibase_core.errors.error_service_resolution import ServiceResolutionError
from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
    ProtocolEventBusSubscriber,
)
from omnibase_infra.contracts.contract_c28_lane_settings import c28_lane_settings
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.kafka_auth import build_aiokafka_auth_kwargs
from omnibase_infra.event_bus.kafka_transport import create_offset_consumer
from omnibase_infra.event_bus.models.model_event_headers import ModelEventHeaders
from omnibase_infra.handlers._c28_lane_constants import LIVE_WINDOW_SQL
from omnibase_infra.handlers._error_c28_lane_input import C28LaneInputError
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.models.model_c28_lane_readers import ModelC28LaneReaders
from omnibase_infra.models.model_c28_lane_settings import ModelC28LaneSettings
from omnibase_infra.protocols.protocol_c28_bus_reader import ProtocolC28BusReader
from omnibase_infra.protocols.protocol_c28_exposure_reader import (
    ProtocolC28ExposureReader,
)
from omnibase_infra.protocols.protocol_c28_live_groups_reader import (
    ProtocolC28LiveGroupsReader,
)
from omnibase_infra.runtime.models.model_http_client_config import ModelHttpClientConfig
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)
from omnibase_infra.runtime.providers.provider_http_client import ProviderHttpClient
from omnibase_infra.runtime.providers.provider_postgres_pool import (
    ProviderPostgresPool,
)
from omnibase_infra.topics.topic_namespace import (
    apply_topic_namespace,
    resolve_topic_namespace,
)

#: The setting that names the analytics database login in the runtime's environment.
ANALYTICS_DSN_SETTING = "OMNIDASH_ANALYTICS_DB_URL"
#: The bus a lane check reads is Kafka; the in-memory bus has no broker to read.
_KAFKA_ONLY = "the runtime's bus is not a Kafka bus, so there is no broker to read"


class C28BusReaderOverKafkaConfig(ProtocolC28BusReader):
    """Offsets, one message and one publish on the broker the runtime's own bus uses."""

    def __init__(
        self,
        bus: EventBusKafka,
        loop: asyncio.AbstractEventLoop,
        access: ModelC28BusAccess,
    ) -> None:
        self._bus = bus
        self._config = bus.config
        self._loop = loop
        self._access = access
        self._namespace = resolve_topic_namespace()

    def _physical(self, topic: str) -> str:
        return apply_topic_namespace(topic, namespace=self._namespace)

    def high_watermarks(self, topic: str) -> dict[int, int]:
        return asyncio.run(self._high_watermarks(topic))

    def newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        return asyncio.run(self._newest_message(topic))

    def publish(self, topic: str, value: bytes, headers: Mapping[str, str]) -> int:
        return asyncio.run(self._publish(topic, value, headers))

    def values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        return asyncio.run(self._values_between(topic, lows, highs))

    async def _partitions(self, physical: str) -> list[int]:
        """The topic's partitions, from the admin client's own metadata request.

        A group-less offset consumer that has subscribed to nothing answers ``partitions_for_topic``
        with None, so the partitions are never read off it.
        """
        admin = AIOKafkaAdminClient(
            bootstrap_servers=self._config.bootstrap_servers,
            request_timeout_ms=int(self._access.bus_call_timeout_seconds * 1000),
            **build_aiokafka_auth_kwargs(self._config),
        )
        try:
            await asyncio.wait_for(
                admin.start(), timeout=self._access.bus_call_timeout_seconds
            )
            described = await asyncio.wait_for(
                admin.describe_topics([physical]),
                timeout=self._access.bus_call_timeout_seconds,
            )
        finally:
            await admin.close()
        found = sorted(
            int(part["partition"])
            for entry in described
            if entry.get("error_code") == 0
            for part in entry.get("partitions", [])
        )
        if not found:
            raise C28LaneInputError(f"topic {physical} is not readable")
        return found

    async def _high_watermarks(self, topic: str) -> dict[int, int]:
        physical = self._physical(topic)
        consumer = create_offset_consumer(self._config)
        try:
            await asyncio.wait_for(
                consumer.start(), timeout=self._access.bus_call_timeout_seconds
            )
            partitions = await self._partitions(physical)
            ends = await asyncio.wait_for(
                consumer.end_offsets([TopicPartition(physical, p) for p in partitions]),
                timeout=self._access.bus_call_timeout_seconds,
            )
            return {tp.partition: int(offset) for tp, offset in ends.items()}
        except (KafkaError, OSError, TimeoutError) as exc:
            raise C28LaneInputError(
                f"bus read of {topic} failed: {type(exc).__name__}"
            ) from exc
        finally:
            await consumer.stop()

    async def _newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        highs = await self._high_watermarks(topic)
        partition, high = max(highs.items(), key=lambda item: item[1])
        if high <= 0:
            raise C28LaneInputError(f"topic {topic} holds no message to copy")
        physical = self._physical(topic)
        consumer = create_offset_consumer(self._config)
        try:
            await asyncio.wait_for(
                consumer.start(), timeout=self._access.bus_call_timeout_seconds
            )
            position = TopicPartition(physical, partition)
            consumer.assign([position])
            consumer.seek(position, high - 1)
            message = await asyncio.wait_for(
                consumer.getone(), timeout=self._access.bus_call_timeout_seconds
            )
        except (KafkaError, OSError, TimeoutError) as exc:
            raise C28LaneInputError(
                f"bus read of {topic} failed: {type(exc).__name__}"
            ) from exc
        finally:
            await consumer.stop()
        if message.value is None:
            raise C28LaneInputError(f"newest {topic} message was not readable")
        headers = {
            str(key): raw.decode("utf-8", "replace")
            if isinstance(raw, bytes)
            else str(raw)
            for key, raw in (message.headers or [])
        }
        return message.offset, message.value, headers

    async def _publish(
        self, topic: str, value: bytes, headers: Mapping[str, str]
    ) -> int:
        """Publish through the runtime's own bus, on the loop that bus runs on."""
        try:
            sent = ModelEventHeaders(
                correlation_id=UUID(headers["correlation_id"]),
                message_id=UUID(headers["message_id"]),
                timestamp=datetime.fromisoformat(headers["timestamp"]),
                source=headers.get("source", "c28-consumer-flow-check"),
                event_type=headers.get("event_type", "c28.consumer-flow-probe"),
            )
            receipt = await asyncio.wait_for(
                asyncio.wrap_future(
                    asyncio.run_coroutine_threadsafe(
                        self._bus.publish(topic, None, value, sent), self._loop
                    )
                ),
                timeout=self._access.bus_call_timeout_seconds,
            )
        except Exception as exc:
            raise C28LaneInputError(
                f"publish to {topic} was not delivered: {type(exc).__name__}"
            ) from exc
        return receipt.offset

    async def _values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        wanted = {
            partition: (lows.get(partition, 0), high)
            for partition, high in highs.items()
            if high > lows.get(partition, 0)
        }
        if not wanted:
            return []
        physical = self._physical(topic)
        consumer = create_offset_consumer(self._config)
        values: list[bytes] = []
        try:
            await asyncio.wait_for(
                consumer.start(), timeout=self._access.bus_call_timeout_seconds
            )
            positions = {p: TopicPartition(physical, p) for p in wanted}
            consumer.assign(list(positions.values()))
            for partition, (low, _high) in wanted.items():
                consumer.seek(positions[partition], low)
            remaining = {p: high - low for p, (low, high) in wanted.items()}
            deadline = time.monotonic() + self._access.bus_range_read_seconds
            while any(count > 0 for count in remaining.values()):
                if time.monotonic() >= deadline:
                    raise C28LaneInputError(f"bus range read of {topic} did not finish")
                batch = await consumer.getmany(
                    timeout_ms=self._access.bus_poll_milliseconds
                )
                for records in batch.values():
                    for record in records:
                        limit = wanted.get(record.partition)
                        if (
                            limit is not None
                            and record.value is not None
                            and record.offset < limit[1]
                        ):
                            values.append(record.value)
                            remaining[record.partition] -= 1
            return values
        except (KafkaError, OSError) as exc:
            raise C28LaneInputError(
                f"bus read of {topic} failed: {type(exc).__name__}"
            ) from exc
        finally:
            await consumer.stop()


class C28ExposureReaderOverHttpProvider(ProtocolC28ExposureReader):
    """One GET of the exposure through the runtime's shared HTTP client provider."""

    def get_json(self, url: str, timeout_seconds: float) -> object:
        return asyncio.run(self._get(url, timeout_seconds))

    async def _get(self, url: str, timeout_seconds: float) -> object:
        client = await ProviderHttpClient(
            ModelHttpClientConfig(timeout_seconds=timeout_seconds)
        ).create()
        try:
            response = await client.get(url)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise C28LaneInputError(f"GET {url}: {type(exc).__name__}: {exc}") from exc
        finally:
            await ProviderHttpClient.close(client)


class C28LiveGroupsReaderOverPostgresProvider(ProtocolC28LiveGroupsReader):
    """The live-groups query through the runtime's PostgreSQL pool provider."""

    def __init__(
        self, config: ModelPostgresPoolConfig, access: ModelC28BusAccess
    ) -> None:
        self._config = config
        self._access = access

    def live_groups(self) -> list[str]:
        return asyncio.run(self._read())

    async def _read(self) -> list[str]:
        try:
            pool = await asyncio.wait_for(
                ProviderPostgresPool(self._config).create(),
                timeout=self._access.database_connect_timeout_seconds,
            )
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            raise C28LaneInputError(
                f"analytics connect failed: {type(exc).__name__}"
            ) from exc
        try:
            rows = await pool.fetch(
                LIVE_WINDOW_SQL,
                timeout=self._access.database_statement_timeout_ms / 1000,
            )
            return [str(row[0]) for row in rows]
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            raise C28LaneInputError(
                f"analytics read failed: {type(exc).__name__}"
            ) from exc
        finally:
            await ProviderPostgresPool.close(pool)


async def _resolved[T](
    container: ModelONEXContainer, protocol: type[T], build: Callable[[], T]
) -> T:
    """The container's service under ``protocol``, or the one ``build`` makes, registered."""
    key: type[object] = protocol
    try:
        return cast("T", await container.get_service_async(key))
    except ServiceResolutionError:
        made = build()
        await container.service_registry.register_instance(
            interface=key, instance=made, scope=EnumInjectionScope.GLOBAL
        )
        return made


async def resolve_c28_lane_readers(
    container: ModelONEXContainer,
    access: ModelC28BusAccess,
    *,
    env: Mapping[str, str] | None = None,
) -> ModelC28LaneReaders:
    """The three readers of one lane check, from the container, or built and registered here.

    Raises:
        C28LaneInputError: a reader is neither registered nor buildable; the message
            names the missing setting or service and never a value.
    """
    settings = os.environ if env is None else env

    def bus() -> ProtocolC28BusReader:
        runtime_bus_key: type[object] = ProtocolEventBusSubscriber
        runtime_bus = container.get_service(runtime_bus_key)
        if not isinstance(runtime_bus, EventBusKafka):
            raise C28LaneInputError(_KAFKA_ONLY)
        return C28BusReaderOverKafkaConfig(
            runtime_bus, asyncio.get_running_loop(), access
        )

    def groups() -> ProtocolC28LiveGroupsReader:
        dsn = settings.get(ANALYTICS_DSN_SETTING, "")
        if not dsn:
            raise C28LaneInputError(
                f"the analytics database login {ANALYTICS_DSN_SETTING} is not in the environment"
            )
        try:
            config = ModelPostgresPoolConfig.from_dsn(dsn, min_size=1, max_size=1)
        except ValueError as exc:
            # The message of a parse error can quote the login; the type is enough.
            raise C28LaneInputError(
                f"{ANALYTICS_DSN_SETTING} is not a database address: "
                f"{type(exc).__name__}"
            ) from exc
        return C28LiveGroupsReaderOverPostgresProvider(config, access)

    try:
        return ModelC28LaneReaders(
            bus=await _resolved(container, ProtocolC28BusReader, bus),
            exposure=await _resolved(
                container,
                ProtocolC28ExposureReader,
                C28ExposureReaderOverHttpProvider,
            ),
            groups=await _resolved(container, ProtocolC28LiveGroupsReader, groups),
            settings=await _resolved(
                container, ModelC28LaneSettings, c28_lane_settings
            ),
        )
    except ServiceResolutionError as exc:
        raise C28LaneInputError(
            f"the runtime's container does not carry a C28 lane reader: {type(exc).__name__}"
        ) from exc

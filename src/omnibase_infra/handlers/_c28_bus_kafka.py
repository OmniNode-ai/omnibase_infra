# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The bus reads and the one write the C28 check makes without a container runtime (OMN-28024).

The lab dev bus runs the check from a pod that has no docker socket, so ``rpk`` inside the
broker's container is not reachable. The same reads are made through the bus client the
runtime already carries, with the pod's own login. The login comes from the runtime's
environment and is never printed: an error names a setting, never its value.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)

if TYPE_CHECKING:
    from confluent_kafka import Consumer, KafkaError, Message

_LOGIN_SETTINGS = (
    "KAFKA_BOOTSTRAP_SERVERS",
    "KAFKA_SASL_USERNAME",
    "KAFKA_SASL_PASSWORD",
)


class ConsumerFlowBusKafka:
    """Watermarks, the newest message, one publish and an offset range, over the bus client."""

    def __init__(self, env: Mapping[str, str], access: ModelC28BusAccess) -> None:
        self._access = access
        missing = [name for name in _LOGIN_SETTINGS if not env.get(name)]
        if missing:
            raise ConsumerFlowInputError(
                f"the bus login is not in the environment: {missing}"
            )
        self._conf: dict[str, str | int | float | bool] = {
            "bootstrap.servers": env["KAFKA_BOOTSTRAP_SERVERS"],
            "security.protocol": env.get("KAFKA_SECURITY_PROTOCOL", "SASL_PLAINTEXT"),
            "sasl.mechanism": env.get("KAFKA_SASL_MECHANISM", "SCRAM-SHA-256"),
            "sasl.username": env["KAFKA_SASL_USERNAME"],
            "sasl.password": env["KAFKA_SASL_PASSWORD"],
        }

    def _consumer(self) -> Consumer:
        from confluent_kafka import Consumer

        return Consumer(
            {
                **self._conf,
                "group.id": f"c28-check-{uuid.uuid4().hex[:12]}",
                "enable.auto.commit": False,
            }
        )

    def high_watermarks(self, topic: str) -> dict[int, int]:
        """Each partition's high watermark of ``topic``."""
        from confluent_kafka import KafkaException, TopicPartition

        consumer = self._consumer()
        try:
            entry = consumer.list_topics(
                topic, timeout=self._access.bus_call_timeout_seconds
            ).topics.get(topic)
            if entry is None or entry.error:
                raise ConsumerFlowInputError(f"topic {topic} is not readable")
            return {
                partition: consumer.get_watermark_offsets(
                    TopicPartition(topic, partition),
                    timeout=self._access.bus_call_timeout_seconds,
                )[1]
                for partition in entry.partitions
            }
        except KafkaException as exc:
            raise ConsumerFlowInputError(
                f"bus read of {topic} failed: {type(exc).__name__}"
            ) from exc
        finally:
            consumer.close()

    def newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        """Offset, value and headers of the newest message of ``topic``."""
        from confluent_kafka import KafkaException, TopicPartition

        highs = self.high_watermarks(topic)
        partition, high = max(highs.items(), key=lambda item: item[1])
        if high <= 0:
            raise ConsumerFlowInputError(f"topic {topic} holds no message to copy")
        consumer = self._consumer()
        try:
            consumer.assign([TopicPartition(topic, partition, high - 1)])
            message = consumer.poll(self._access.bus_call_timeout_seconds)
            value = None if message is None or message.error() else message.value()
            if message is None or value is None:
                raise ConsumerFlowInputError(f"newest {topic} message was not readable")
            offset = message.offset()
            if offset is None:
                raise ConsumerFlowInputError(f"newest {topic} message has no offset")
            raw_headers = cast("list[tuple[str, bytes | str]]", message.headers() or [])
            headers = {
                str(key): raw.decode("utf-8", "replace")
                if isinstance(raw, bytes)
                else str(raw)
                for key, raw in raw_headers
            }
            return offset, value, headers
        except KafkaException as exc:
            raise ConsumerFlowInputError(
                f"bus read of {topic} failed: {type(exc).__name__}"
            ) from exc
        finally:
            consumer.close()

    def publish(self, topic: str, value: bytes, headers: Mapping[str, str]) -> int:
        """Publish one message and return the offset the broker stored it at."""
        from confluent_kafka import KafkaException, Producer

        reports: list[tuple[KafkaError | None, int]] = []

        def on_delivery(error: KafkaError | None, message: Message) -> None:
            offset = message.offset()
            reports.append((error, -1 if offset is None else offset))

        try:
            producer = Producer(self._conf)
            producer.produce(
                topic,
                value=value,
                headers=[(key, text.encode("utf-8")) for key, text in headers.items()],
                on_delivery=on_delivery,
            )
            producer.flush(self._access.bus_call_timeout_seconds)
        except (KafkaException, BufferError) as exc:
            raise ConsumerFlowInputError(
                f"publish to {topic} failed: {type(exc).__name__}"
            ) from exc
        if not reports or reports[0][0] is not None:
            reason = "no delivery report" if not reports else str(reports[0][0])
            raise ConsumerFlowInputError(
                f"publish to {topic} was not delivered: {reason}"
            )
        return reports[0][1]

    def values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        """Every message value from ``lows`` up to, not including, ``highs``."""
        from confluent_kafka import TopicPartition

        wanted = {
            partition: (lows.get(partition, 0), high)
            for partition, high in highs.items()
            if high > lows.get(partition, 0)
        }
        if not wanted:
            return []
        consumer = self._consumer()
        values: list[bytes] = []
        try:
            consumer.assign(
                [TopicPartition(topic, p, low) for p, (low, _high) in wanted.items()]
            )
            remaining = {p: high - low for p, (low, high) in wanted.items()}
            deadline = time.monotonic() + self._access.bus_range_read_seconds
            while any(count > 0 for count in remaining.values()):
                if time.monotonic() >= deadline:
                    raise ConsumerFlowInputError(
                        f"bus range read of {topic} did not finish"
                    )
                message = consumer.poll(5)
                if message is None or message.error():
                    continue
                partition = message.partition()
                value = message.value()
                offset = message.offset()
                if (
                    partition in remaining
                    and value is not None
                    and offset is not None
                    and offset < wanted[partition][1]
                ):
                    values.append(value)
                    remaining[partition] -= 1
            return values
        finally:
            consumer.close()

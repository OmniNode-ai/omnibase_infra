# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One reader process for the OMN-19260 integration test.

It reads one topic through the real ``EventBusKafka`` and appends every
dispatched value to a file. A value that starts with ``poison`` then ends the
process from inside the dispatch with ``os._exit``, which runs no handler, no
commit and no clean shutdown.

Arguments: bootstrap servers, topic, dead letter topic, group id, record file.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig

EXIT_POISONED = 17
# Long past consumer_dispatch_withhold_after_seconds, so the count is committed.
SECONDS_BEFORE_DEATH = 3.0
LIFETIME_SECONDS = 120.0


async def _main() -> None:
    bootstrap, topic, dead_letter_topic, group_id, record_file = sys.argv[1:6]
    record = Path(record_file)
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=bootstrap,
            environment="local",
            dead_letter_topic=dead_letter_topic,
            consumer_in_flight_delivery_limit=2,
            consumer_dispatch_withhold_after_seconds=0.2,
            session_timeout_ms=6000,
            heartbeat_interval_ms=1000,
            auto_offset_reset="earliest",
        )
    )
    await bus.start()

    async def _on_message(message: ModelEventMessage) -> None:
        value = message.value.decode()
        with record.open("a", encoding="utf-8") as handle:
            handle.write(value + "\n")
        if value.startswith("poison"):
            await asyncio.sleep(SECONDS_BEFORE_DEATH)
            os._exit(EXIT_POISONED)

    await bus.subscribe(topic, on_message=_on_message, group_id=group_id)
    await asyncio.sleep(LIFETIME_SECONDS)


if __name__ == "__main__":
    asyncio.run(_main())

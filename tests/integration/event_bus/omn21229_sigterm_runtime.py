# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A minimal runtime process for the OMN-21229 SIGTERM case.

Started by ``test_subscription_lifecycle_real_broker_omn21229.py`` as a child
process. It does what the runtime kernel does on termination: a SIGTERM
handler closes the bus, which pauses every subscription, lets the in-flight
callback finish and stops. It prints one line per event so the parent can
sequence the signal and read the outcome:

``group=<consumer group>``  after the subscription is live
``started=<offset>``        when a callback begins
``completed=<offset>``      when a callback returns

Arguments: ``bootstrap topic group seconds [max_in_flight drain grace
signal_before]``. ``seconds`` is a comma list of callback durations by offset,
the last one repeating. ``signal_before`` names an offset: the process sends
itself SIGTERM after that record was taken from the fetched batch and before
its callback is dispatched, a window an outside signal cannot be aimed at.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from unittest.mock import patch

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.event_bus.model_in_flight_delivery_count import (
    ModelInFlightDeliveryCount,
)


def _signal_before_dispatch(offset: int, terminated: asyncio.Event) -> None:
    real_read = ModelInFlightDeliveryCount.read

    async def _read(delivery: ModelInFlightDeliveryCount, first: bool) -> None:
        await real_read(delivery, first)
        if delivery._offset == offset:
            os.kill(os.getpid(), signal.SIGTERM)
            await terminated.wait()
            await asyncio.sleep(0.2)  # let close() pause the subscriptions

    patch.object(ModelInFlightDeliveryCount, "read", _read).start()


async def main(
    bootstrap: str,
    topic: str,
    group_id: str,
    seconds: str,
    max_in_flight: str = "1",
    drain: str = "20.0",
    grace: str = "3.0",
    signal_before: str = "-1",
) -> None:
    durations = [float(value) for value in seconds.split(",")]
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers=bootstrap,
            environment="local",
            timeout_seconds=30,
            auto_offset_reset="earliest",
            consumer_shutdown_drain_seconds=float(drain),
            consumer_shutdown_cancel_grace_seconds=float(grace),
        )
    )
    await bus.start()
    terminated = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, terminated.set)
    _signal_before_dispatch(int(signal_before), terminated)
    bus.declare_consume_concurrency(
        topic=topic, group_id=group_id, max_in_flight_records=int(max_in_flight)
    )

    async def _callback(message: ModelEventMessage) -> None:
        print(f"started={message.offset}", flush=True)
        await asyncio.sleep(durations[min(int(message.offset), len(durations) - 1)])
        print(f"completed={message.offset}", flush=True)

    await bus.subscribe(topic, group_id=group_id, on_message=_callback)
    consumer = bus._group_consumers[(topic, group_id)]
    print(f"group={consumer._group_id}", flush=True)

    await terminated.wait()
    await bus.close()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))

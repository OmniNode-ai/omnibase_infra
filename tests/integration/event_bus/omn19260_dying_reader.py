# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""One reader process for the OMN-19260 integration tests.

It reads one topic through the real ``EventBusKafka`` and appends every
dispatched value to a file. A value that starts with ``poison`` then ends the
process from inside the dispatch with ``os._exit``, which runs no handler, no
commit and no clean shutdown.

A value that starts with ``unsent`` is held first and written outside after, one
that starts with ``sent`` is written outside first and held after. The outside
write is a ``wrote <value>`` line in the file. A value that starts with
``raises`` raises on every delivery, one that starts with ``flaky`` raises on the
first only and is written on a later one. SIGTERM closes the bus and ends
the process, as a deleted pod does; the drain is shorter than a long hold.

Arguments: bootstrap servers, topic, dead letter topic, group id, record file,
then optionally the seconds to hold, ``declined`` for a subscription whose
contract declines redelivery, ``concurrent`` for one that declares
``consume_concurrency``, ``instance=<id>``, the static member id of one replica
among several on the same host, and ``contract=<path>``, a contract file whose
answer about a failed delivery reaches the bus as auto-wiring hands it over: the
loader, then the subscribe preflight (OMN-28311).
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models import ModelEventMessage
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.handlers.handler_contract_subscribe_preflight import (
    HandlerContractSubscribePreflight,
)
from omnibase_infra.models.event_bus.model_contract_subscribe_preflight_request import (
    ModelContractSubscribePreflightRequest,
)
from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
    ModelConsumeConcurrency,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)

EXIT_POISONED = 17
# Long past consumer_dispatch_withhold_after_seconds, so the count is committed.
SECONDS_BEFORE_DEATH = 3.0
LIFETIME_SECONDS = 120.0


async def _main() -> None:
    bootstrap, topic, dead_letter_topic, group_id, record_file = sys.argv[1:6]
    hold = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    declined = "declined" in sys.argv[7:]
    concurrent = "concurrent" in sys.argv[7:]
    instance = next(
        (
            a.removeprefix("instance=")
            for a in sys.argv[7:]
            if a.startswith("instance=")
        ),
        None,
    )
    contract_path = next(
        (
            a.removeprefix("contract=")
            for a in sys.argv[7:]
            if a.startswith("contract=")
        ),
        None,
    )
    record = Path(record_file)
    stopping = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopping.set)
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
            consumer_shutdown_drain_seconds=1.0,
            group_instance_id=instance,
        )
    )
    await bus.start()

    def _append(line: str) -> None:
        with record.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    async def _on_message(message: ModelEventMessage) -> None:
        value = message.value.decode()
        _append(value)
        if value.startswith("raises"):
            raise RuntimeError("planted handler failure")
        if value.startswith("flaky"):
            if record.read_text(encoding="utf-8").splitlines().count(value) == 1:
                raise RuntimeError("planted handler failure")
            _append(f"wrote {value}")
        if value.startswith("sent"):
            _append(f"wrote {value}")
        if value.startswith(("sent", "unsent")):
            await asyncio.sleep(hold)
        if value.startswith("unsent"):
            _append(f"wrote {value}")
        if value.startswith("poison"):
            await asyncio.sleep(SECONDS_BEFORE_DEATH)
            os._exit(EXIT_POISONED)

    if contract_path is not None:
        contract = ModelDiscoveredContract(
            name="node_planted",
            node_type="EFFECT_GENERIC",
            contract_version=ModelContractVersion(major=1, minor=0, patch=0),
            contract_path=Path(contract_path),
            entry_point_name="node_planted",
            package_name="omnibase_infra",
        )
        preflight = HandlerContractSubscribePreflight.from_contract(
            contract,
            concurrency=ModelConsumeConcurrency(),
            environ={},
            event_bus=bus,
            environment="local",
            consumer_group=group_id,
        )
        await preflight.handle(ModelContractSubscribePreflightRequest(topic=topic))
    elif declined:
        bus.declare_failed_delivery(topic=topic, group_id=group_id, redeliver=False)
    if concurrent:
        bus.declare_consume_concurrency(
            topic=topic, group_id=group_id, max_in_flight_records=2
        )
    await bus.subscribe(topic, on_message=_on_message, group_id=group_id)
    try:
        await asyncio.wait_for(stopping.wait(), LIFETIME_SECONDS)
    except TimeoutError:
        return
    await bus.close()


if __name__ == "__main__":
    asyncio.run(_main())

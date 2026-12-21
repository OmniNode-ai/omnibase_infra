# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 check reads its lane over HTTP, the bus and the database, with no docker (OMN-28024).

The lab dev bus runs the check from the consumer node's pod, which has no container runtime
socket. These tests drive the bus target over fakes of the three reads and hold three things:
a lane that behaves reads pass, a refusal the seam never made reads fail rather than
could_not_run, and the clause a pod cannot take (the checkout's tests) is named in the result
instead of being graded as held.

Ticket: OMN-28024
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import cast

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_core.protocols.event_bus.protocol_event_bus_subscriber import (
    ProtocolEventBusSubscriber,
)
from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.handlers._c28_bus_lane import (
    lane_environment,
)
from omnibase_infra.handlers._c28_bus_observer import (
    ConsumerFlowBusObserver,
    grade_consumer_flow_bus,
)
from omnibase_infra.handlers._c28_lane_readers import (
    ANALYTICS_DSN_SETTING,
    resolve_c28_lane_readers,
)
from omnibase_infra.models.model_c28_bus_access import ModelC28BusAccess
from omnibase_infra.models.model_c28_lane_readers import ModelC28LaneReaders
from omnibase_infra.nodes.node_board_probe_effect.handlers._consumer_flow_constants import (
    APPLIED_TOPIC,
    KINDS,
    PROBE_CID_PREFIX,
)
from omnibase_infra.nodes.node_board_probe_effect.handlers._error_consumer_flow_input import (
    ConsumerFlowInputError,
)
from omnibase_infra.nodes.node_board_probe_effect.models import EnumBoardProbeOutcome
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_observation import (
    ModelConsumerFlowObservation,
)
from omnibase_infra.nodes.node_board_probe_effect.models.model_consumer_flow_request import (
    ModelConsumerFlowRequest,
)
from omnibase_infra.protocols.protocol_c28_bus_reader import ProtocolC28BusReader

pytestmark = pytest.mark.unit

ENV = "sample"
PROJECT = "omnibase-infra-sample"
KIND_TOPIC = {kind: topic for kind, _prefix, topic, _counter in KINDS}
AUDIT = f"{ENV}.omnibase_infra.node_ledger_projection_compute.consume.1.6.1"
REDUCER = f"{ENV}.omnimarket.projection_consumer_flow.consume.1.0.1"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


class _Exposure:
    """The lane's exposure: one page whose windows advance on every read."""

    def __init__(self) -> None:
        self.reads = 0

    def get_json(self, url: str, timeout_seconds: float) -> object:
        self.reads += 1
        window = f"2026-12-21T10:{self.reads:02d}:00+00:00"
        rows = [
            {
                "projection_cursor": self.reads,
                "consumer_group": AUDIT,
                "topic": KIND_TOPIC["audit_projection_consumer"],
                "window_start": window,
                "messages_in": 9,
                "messages_out": 0,
                "flow_state": "FLOWING",
            },
            {
                "projection_cursor": self.reads + 1000,
                "consumer_group": REDUCER,
                "topic": KIND_TOPIC["publishing_reducer"],
                "window_start": window,
                "messages_in": 9,
                "messages_out": 4,
                "flow_state": "FLOWING",
            },
        ]
        return {
            "rows": rows,
            "row_count": len(rows),
            "row_limit": 500,
            "next_cursor": None,
        }


class _Groups:
    """The database reader: the consumer groups with a window in the last ten minutes."""

    def __init__(self, groups: list[str]) -> None:
        self._groups = groups

    def live_groups(self) -> list[str]:
        return list(self._groups)


class _Kafka:
    """The bus: the applied topic grows by itself, the seam dead-letters what it is sent."""

    def __init__(
        self, *, seam_answers: bool = True, publish_refused: bool = False
    ) -> None:
        self.applied = 100
        self.dlq: list[bytes] = []
        self.seam_answers = seam_answers
        self.publish_refused = publish_refused
        self.published: list[tuple[str, bytes, Mapping[str, str]]] = []
        self.natural_on_first_applied_read = False

    def high_watermarks(self, topic: str) -> dict[int, int]:
        if topic == APPLIED_TOPIC:
            self.applied += 7
            if self.natural_on_first_applied_read and not self.dlq:
                self.dlq.append(b'{"natural": true}')
            return {0: self.applied}
        return {0: len(self.dlq)}

    def newest_message(self, topic: str) -> tuple[int, bytes, dict[str, str]]:
        envelope = {"payload": {"ok": True}, "envelope_id": "e", "correlation_id": "c"}
        return 41, json.dumps(envelope).encode("utf-8"), {"source": "runtime"}

    def publish(self, topic: str, value: bytes, headers: Mapping[str, str]) -> int:
        if self.publish_refused:
            raise ConsumerFlowInputError(
                f"publish to {topic} was not delivered: denied"
            )
        self.published.append((topic, value, headers))
        if self.seam_answers:
            self.dlq.append(value)
        return self.applied + 1

    def values_between(
        self, topic: str, lows: Mapping[int, int], highs: Mapping[int, int]
    ) -> list[bytes]:
        return self.dlq[lows.get(0, 0) : highs.get(0, 0)]


def _request() -> ModelConsumerFlowRequest:
    return ModelConsumerFlowRequest(
        subject_lane=PROJECT,
        compose_project=PROJECT,
        base_url="http://lane.invalid:1",
        samples=3,
        sample_interval=20.0,
        injection_wait=60.0,
    )


def _observe(
    kafka: _Kafka | None = None, live: list[str] | None = None
) -> tuple[ModelConsumerFlowObservation, _Kafka]:
    clock = _Clock()
    bus = kafka or _Kafka()
    target = ConsumerFlowBusObserver(
        readers=ModelC28LaneReaders(
            bus=bus,
            exposure=_Exposure(),
            groups=_Groups(live if live is not None else [AUDIT, REDUCER]),
        ),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )
    return asyncio.run(target.observe(_request())), bus


def _grade(
    kafka: _Kafka | None = None, live: list[str] | None = None
) -> tuple[EnumBoardProbeOutcome, tuple[str, ...]]:
    observation, _ = _observe(kafka, live)
    result = grade_consumer_flow_bus(_request(), observation)
    return result.outcome, result.reasons


def test_a_lane_that_behaves_reads_pass_and_names_the_clause_it_did_not_take() -> None:
    outcome, reasons = _grade()

    assert outcome is EnumBoardProbeOutcome.PASS, reasons
    assert "negative" in reasons[0]
    observation, _ = _observe()
    result = grade_consumer_flow_bus(_request(), observation)
    assert not any(item.startswith("negative/") for item in result.evidence_items)


def test_the_check_publishes_one_marked_trigger_and_nothing_else() -> None:
    _, kafka = _observe()

    assert len(kafka.published) == 1
    topic, value, headers = kafka.published[0]
    assert topic == APPLIED_TOPIC
    assert headers["correlation_id"].startswith(PROBE_CID_PREFIX)
    assert set(json.loads(value)["payload"]) == {"c28_probe_marker"}


def test_a_seam_that_dead_letters_nothing_reads_fail_not_could_not_run() -> None:
    outcome, reasons = _grade(_Kafka(seam_answers=False))

    assert outcome is EnumBoardProbeOutcome.FAIL
    assert any("injected_marker_durably_on_the_dlq" in r for r in reasons)


def test_a_refused_publish_reads_fail_with_its_reason() -> None:
    outcome, reasons = _grade(_Kafka(publish_refused=True))

    assert outcome is EnumBoardProbeOutcome.FAIL
    assert any("denied" in r for r in reasons)


def test_a_natural_dead_letter_before_the_injection_reads_fail() -> None:
    kafka = _Kafka()
    kafka.natural_on_first_applied_read = True

    outcome, reasons = _grade(kafka)

    assert outcome is EnumBoardProbeOutcome.FAIL
    assert any("zero_natural_seam_dead_letters" in r for r in reasons)


def test_a_live_group_the_exposure_does_not_serve_reads_fail() -> None:
    outcome, reasons = _grade(
        live=[AUDIT, REDUCER, f"{ENV}.omnimarket.unserved.consume.1"]
    )

    assert outcome is EnumBoardProbeOutcome.FAIL
    assert any("every_live_group_reachable" in r for r in reasons)


def test_live_groups_are_scoped_to_the_graded_lane() -> None:
    outcome, reasons = _grade(live=[AUDIT, REDUCER, "local.omnibase_infra.x.consume.1"])

    assert outcome is EnumBoardProbeOutcome.PASS, reasons


def test_a_lane_the_bus_cannot_read_is_indeterminate_with_the_reason() -> None:
    class _Refusing(_Kafka):
        def high_watermarks(self, topic: str) -> dict[int, int]:
            raise ConsumerFlowInputError(f"bus read of {topic} failed: KafkaError")

    observation, _ = _observe(_Refusing())
    result = grade_consumer_flow_bus(_request(), observation)

    assert result.outcome is EnumBoardProbeOutcome.INDETERMINATE
    assert "bus read of" in result.reasons[0]


def test_lane_environment_is_the_compose_project_suffix() -> None:
    assert lane_environment("omnibase-infra-sample") == "sample"
    assert lane_environment("omnibase-infra-second") == "second"
    with pytest.raises(ConsumerFlowInputError):
        lane_environment("omnibase-infra")


def _container_with(**services: object) -> ModelONEXContainer:
    container = ModelONEXContainer()
    for protocol, instance in services.items():
        key: type[object] = {
            "bus": ProtocolC28BusReader,
            "subscriber": ProtocolEventBusSubscriber,
        }[protocol]
        asyncio.run(container.service_registry.register_instance(key, instance))
    return container


def test_a_reader_the_container_carries_is_the_one_the_check_takes() -> None:
    bus = _Kafka()
    container = _container_with(bus=bus)

    readers = asyncio.run(
        resolve_c28_lane_readers(
            container,
            ModelC28BusAccess(),
            env={
                ANALYTICS_DSN_SETTING: "postgresql://reader:secret@db.invalid:5432/analytics"
            },
        )
    )

    assert readers.bus is bus


def test_a_missing_analytics_login_names_the_setting_and_never_a_value() -> None:
    container = _container_with(bus=_Kafka())

    with pytest.raises(ConsumerFlowInputError) as caught:
        asyncio.run(resolve_c28_lane_readers(container, ModelC28BusAccess(), env={}))

    assert ANALYTICS_DSN_SETTING in str(caught.value)


def test_an_analytics_login_that_is_not_an_address_is_refused_without_quoting_it() -> (
    None
):
    container = _container_with(bus=_Kafka())

    with pytest.raises(ConsumerFlowInputError) as caught:
        asyncio.run(
            resolve_c28_lane_readers(
                container,
                ModelC28BusAccess(),
                env={ANALYTICS_DSN_SETTING: "not-a-database-address-sentinel"},
            )
        )

    assert ANALYTICS_DSN_SETTING in str(caught.value)
    assert "sentinel" not in str(caught.value)


def test_a_runtime_whose_bus_is_not_kafka_has_no_broker_to_read() -> None:
    container = _container_with(subscriber=object())

    with pytest.raises(ConsumerFlowInputError) as caught:
        asyncio.run(
            resolve_c28_lane_readers(
                container,
                ModelC28BusAccess(),
                env={
                    ANALYTICS_DSN_SETTING: "postgresql://reader:secret@db.invalid:5432/analytics"
                },
            )
        )

    assert "not a Kafka bus" in str(caught.value)


def test_the_bus_reader_publishes_through_the_runtime_bus_on_the_loop_it_runs_on() -> (
    None
):
    from datetime import UTC, datetime
    from uuid import uuid4

    from omnibase_infra.handlers._c28_lane_readers import C28BusReaderOverKafkaConfig

    ran_on: list[asyncio.AbstractEventLoop] = []

    class _Receipt:
        offset = 77

    class _Bus:
        config = object()

        async def publish(
            self, topic: str, key: bytes | None, value: bytes, headers: object
        ) -> _Receipt:
            ran_on.append(asyncio.get_running_loop())
            return _Receipt()

    async def scenario() -> tuple[int, asyncio.AbstractEventLoop]:
        loop = asyncio.get_running_loop()
        reader = C28BusReaderOverKafkaConfig(
            cast("EventBusKafka", _Bus()), loop, ModelC28BusAccess()
        )
        headers = {
            "correlation_id": str(uuid4()),
            "message_id": str(uuid4()),
            "timestamp": datetime.now(UTC).isoformat(),
        }
        offset = await asyncio.to_thread(reader.publish, APPLIED_TOPIC, b"{}", headers)
        return offset, loop

    offset, loop = asyncio.run(scenario())

    assert offset == 77
    assert ran_on == [loop]

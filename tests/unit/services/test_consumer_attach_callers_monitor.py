# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The health monitor takes its consumer attach grade from the node (OMN-28648 AC2).

``events.json`` holds, per input, the whole event: the monitor's before the
change where the two agree, and the stated differences applied where they do
not. It was written before any of this was built.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import aiohttp
import pytest

from omnibase_infra.event_bus.event_bus_kafka import EventBusKafka
from omnibase_infra.event_bus.models.config import ModelKafkaEventBusConfig
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.services.health_checker import ServiceHealth
from omnibase_infra.services.service_runtime_health_monitor import (
    ConsumerGroupSnapshot,
    ServiceRuntimeHealthMonitor,
)
from tests.helpers.consumer_attach_callers import (
    FIXTURES,
    FailingVerdict,
    Scenario,
    ScenarioBus,
    base_group_of,
    build_monitor,
    comparable,
    cycle,
    manifest_of,
    stubbed_readings,
)
from tests.helpers.consumer_attach_verdict_checks import (
    GROUP_ENV,
    GROUP_INSTANCE,
    deadline,
    expected_group,
    sync_group,
)
from tests.helpers.consumer_attach_verdict_records import (
    EnumAttachReading,
    ModelAttachGradingRequest,
    ModelAttachReadFailure,
    ModelBrokerGroup,
    ModelExpectedGroup,
)

pytestmark = pytest.mark.unit

_RECORDS = json.loads((FIXTURES / "events.json").read_text(encoding="utf-8"))
_TEN = (
    "discovery_errors",
    "empty_consumer_groups",
    "topic_coverage",
    "projection_attachment",
    "projection_dlq_saturation",
    "projection_write_path",
    "consumer_sync",
    "dispatch_deadline",
    "projection_apply_divergence",
    "projection_delta_dropped",
)
_NINE = (_TEN[0], "consumer_coverage", *_TEN[3:])
_OWNED_OF_SOURCE = {
    "sync": "consumer_sync",
    "deadline": "dispatch_deadline",
    "live": "projection_attachment",
}
# The dimensions the monitor reads itself and the node only grades.
_OTHERS = (
    "discovery_errors",
    "projection_dlq_saturation",
    "projection_write_path",
    "projection_apply_divergence",
    "projection_delta_dropped",
)


def _by_name(event: Any) -> dict[str, Any]:
    return {d.name: d for d in event.dimensions}


@pytest.mark.asyncio
@pytest.mark.parametrize("record", _RECORDS, ids=[r["name"] for r in _RECORDS])
async def test_the_whole_event_is_the_frozen_one(record: dict[str, Any]) -> None:
    request = ModelAttachGradingRequest.model_validate(record["request"])
    scenario = Scenario(request, nonwriting=frozenset(record["nonwriting"]))

    actual = comparable(await cycle(scenario))

    expected = record["expected"]
    if record["compare"] == "whole":
        assert actual == expected
        return
    # A malformed entry has no identity the records can name, so its text is free.
    assert actual["status"] == expected["status"], "grade of the whole"
    assert [d["name"] for d in actual["dimensions"]] == [
        d["name"] for d in expected["dimensions"]
    ]
    grades = {d["name"]: d["status"] for d in actual["dimensions"]}
    assert grades == {d["name"]: d["status"] for d in expected["dimensions"]}
    for source in {m["source"] for m in record["request"]["malformed"]}:
        assert grades[_OWNED_OF_SOURCE[source]] != "HEALTHY"


def _plain(**fields: Any) -> ModelAttachGradingRequest:
    group = expected_group("alpha", "topic-a")
    values: dict[str, Any] = {
        "expected_groups": (group,),
        "broker_groups": (
            ModelBrokerGroup(group_id=group.effective_group_id, state="STABLE"),
        ),
        "live_reading": EnumAttachReading.NOT_AVAILABLE,
    }
    values.update(fields)
    return ModelAttachGradingRequest.model_validate(values)


@pytest.mark.asyncio
async def test_the_event_has_ten_dimensions_in_the_present_order() -> None:
    event = await cycle(Scenario(_plain()))
    assert tuple(d.name for d in event.dimensions) == _TEN


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "broker",
    [
        {"broker_reading": EnumAttachReading.NOT_AVAILABLE},
        {
            "broker_reading": EnumAttachReading.FAILED,
            "broker_failure": ModelAttachReadFailure(
                error_type="TimeoutError", error_text="t"
            ),
        },
    ],
)
async def test_the_event_has_nine_dimensions_without_a_listing(
    broker: dict[str, Any],
) -> None:
    event = await cycle(Scenario(_plain(broker_groups=(), **broker)))
    assert tuple(d.name for d in event.dimensions) == _NINE
    assert (
        event.consumer_group_count,
        event.empty_consumer_group_count,
        event.uncovered_topic_count,
    ) == (0, 0, 0)


@pytest.mark.asyncio
async def test_each_count_comes_from_its_own_set() -> None:
    groups = tuple(expected_group(f"c{i}", f"t{i}") for i in range(6))
    listed = [(g, "STABLE") for g in groups[:2]] + [(groups[2], "EMPTY")]
    request = _plain(
        expected_groups=groups,
        broker_groups=(
            *(
                ModelBrokerGroup(group_id=g.effective_group_id, state=s)
                for g, s in listed
            ),
            ModelBrokerGroup(group_id="stranger-1", state="STABLE"),
            ModelBrokerGroup(group_id="stranger-2", state="EMPTY"),
        ),
    )

    event = await cycle(Scenario(request))

    assert event.consumer_group_count == 5
    assert event.empty_consumer_group_count == 1
    assert event.uncovered_topic_count == 4
    assert event.subscribe_topic_count == 6


def _projection(name: str, *topics: str) -> ModelProjectionContractRef:
    return ModelProjectionContractRef(name=name, subscribe_topics=topics)


@pytest.mark.asyncio
async def test_the_attachment_counts_are_of_the_judged_projections() -> None:
    live = (expected_group("alpha", "topic-a"),)
    projections = tuple(_projection(f"attached-{i}", "topic-a") for i in range(3)) + (
        _projection("lost-1", "gone-1"),
        _projection("lost-2", "gone-2"),
        _projection("sleeping", "gone-3"),
        _projection("idle", "gone-4"),
    )
    request = _plain(
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=live,
        projections=projections,
        awaiting_first_request=("sleeping",),
        idle_topics=("gone-4",),
    )

    event = await cycle(Scenario(request, nonwriting=frozenset({"attached-0"})))

    assert event.projection_count == 6, "attached ones are judged too"
    assert event.unattached_projection_count == 2
    assert event.nonwriting_projection_count == 0
    detail = _by_name(event)["projection_attachment"].detail
    assert detail.startswith("2/6 declared projection(s) have no attached consumer")
    assert "1 dormant by lazy start" in detail


@pytest.mark.asyncio
async def test_a_dormant_projection_is_not_a_nonwriting_one() -> None:
    projections = (
        _projection("sleeping-1", "gone-1"),
        _projection("sleeping-2", "gone-2"),
        _projection("silent", "topic-a"),
    )
    request = _plain(
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(expected_group("alpha", "topic-a"),),
        projections=projections,
        awaiting_first_request=("sleeping-1", "sleeping-2"),
    )
    nonwriting = ModelAttachGradingRequest.model_validate(request.model_dump())

    with_nonwriting = Scenario(nonwriting, nonwriting=frozenset({"silent"}))
    # The nonwriting set is resolved against the manifest's projections.
    with patch(
        "omnibase_infra.services.service_runtime_health_monitor."
        "select_kernel_nonwriting_projections",
        return_value=(projections[2],),
    ):
        event = await cycle(with_nonwriting)

    assert event.nonwriting_projection_count == 1
    assert event.unattached_projection_count == 0


@pytest.mark.asyncio
async def test_twelve_projection_names_reach_the_log_whole(
    caplog: pytest.LogCaptureFixture,
) -> None:
    names = tuple(f"lost-{i:02d}" for i in range(12))
    sleeping = tuple(f"sleeping-{i:02d}" for i in range(10))
    request = _plain(
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(expected_group("alpha", "topic-a"),),
        projections=tuple(_projection(n, "gone") for n in (*names, *sleeping)),
        awaiting_first_request=sleeping,
    )
    with caplog.at_level(logging.INFO):
        await cycle(Scenario(request))
    messages = [r.getMessage() for r in caplog.records]
    assert any(", ".join(names) in m for m in messages), "unattached list cut"
    assert any(", ".join(sleeping) in m for m in messages), "dormant list cut"


# --- missing coverage and identity --------------------------------------------


def _live_eleven(
    waiting: int, extra: int = 0
) -> tuple[ModelAttachGradingRequest, tuple[ModelExpectedGroup, ...]]:
    groups = tuple(expected_group(f"c{i:02d}", f"t{i:02d}") for i in range(11 + extra))
    request = _plain(
        expected_groups=groups,
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=groups,
        broker_groups=(),
        awaiting_first_request=tuple(g.contract_name for g in groups[:waiting]),
    )
    return request, groups


@pytest.mark.asyncio
async def test_a_live_group_is_looked_up_by_its_contract_name() -> None:
    request, groups = _live_eleven(waiting=1)
    assert groups[0].base_group_id != groups[0].contract_name

    event = await cycle(Scenario(request))

    assert event.uncovered_topic_count == 10
    assert _by_name(event)["topic_coverage"].status == "DEGRADED"
    assert f"({groups[1].base_group_id}:" in _by_name(event)["topic_coverage"].detail


@pytest.mark.asyncio
async def test_twelve_missing_with_one_waiting_stays_critical() -> None:
    request, _ = _live_eleven(waiting=1, extra=1)
    event = await cycle(Scenario(request))
    assert event.uncovered_topic_count == 11
    assert _by_name(event)["topic_coverage"].status == "CRITICAL"


@pytest.mark.asyncio
async def test_an_unmatched_live_group_is_not_exempt_by_an_idle_topic() -> None:
    known = expected_group("alpha", "shared")
    stranger = ModelExpectedGroup(
        contract_name="ghost",
        topic="shared",
        base_group_id="ghost-base",
        effective_group_id="ghost-base.__t.shared",
    )
    request = _plain(
        expected_groups=(known,),
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(known, stranger),
        broker_groups=(),
        idle_topics=("shared",),
    )

    event = await cycle(Scenario(request, manifest=manifest_of({"alpha": ("shared",)})))

    assert event.uncovered_topic_count == 1
    assert "ghost-base" in _by_name(event)["topic_coverage"].detail


@pytest.mark.asyncio
async def test_an_unmatched_base_id_is_not_exempt_by_an_awaiting_name() -> None:
    stranger = ModelExpectedGroup(
        contract_name="ghost",
        topic="topic-a",
        base_group_id="waiting-name",
        effective_group_id="waiting-name.__t.topic-a",
    )
    request = _plain(
        expected_groups=(),
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(stranger,),
        broker_groups=(),
        awaiting_first_request=("waiting-name",),
    )

    event = await cycle(Scenario(request, manifest=manifest_of({})))

    assert event.uncovered_topic_count == 1


@pytest.mark.asyncio
async def test_two_names_with_one_base_id_do_not_depend_on_manifest_order() -> None:
    first, second = "twin_node", "Twin_Node"
    assert base_group_of(first) == base_group_of(second)
    group = expected_group(first, "topic-a")
    # Either twin may be the one waiting: neither name is the group's for sure.
    for waiting in (first, second):
        request = _plain(
            expected_groups=(group,),
            live_reading=EnumAttachReading.ANSWERED,
            live_groups=(group,),
            broker_groups=(),
            awaiting_first_request=(waiting,),
        )
        events = []
        for names in ((first, second), (second, first)):
            manifest = manifest_of(dict.fromkeys(names, ("topic-a",)))
            events.append(await cycle(Scenario(request, manifest=manifest)))

        assert comparable(events[0]) == comparable(events[1])
        assert events[0].uncovered_topic_count == 1, "a name not unique is unknown"


def _runtime_effective_id(
    base: str, topic: str, instance_id: str | None = GROUP_INSTANCE
) -> str:
    """The id the runtime's own subscription path gives ``base`` on ``topic``."""
    bus = EventBusKafka(
        config=ModelKafkaEventBusConfig(
            bootstrap_servers="broker.invalid:9092", instance_id=instance_id
        )
    )
    return bus._resolve_effective_group_id(base, topic, UUID(int=0), (topic, base))


async def _coverage_of(
    contract: str,
    *,
    listed_env: str,
    monitor_env: str,
    environ: dict[str, str],
    live: bool,
    instance_id: str | None = GROUP_INSTANCE,
) -> Any:
    """Coverage when the broker lists what the runtime subscribes with."""
    base = base_group_of(contract, environment=listed_env)
    effective = _runtime_effective_id(base, "topic-a", instance_id)
    group = ModelExpectedGroup(
        contract_name=contract,
        topic="topic-a",
        base_group_id=base,
        effective_group_id=effective,
    )
    request = _plain(
        expected_groups=(group,),
        live_reading=EnumAttachReading.ANSWERED
        if live
        else EnumAttachReading.NOT_AVAILABLE,
        live_groups=(group,) if live else (),
        broker_groups=(ModelBrokerGroup(group_id=effective, state="STABLE"),),
    )
    event = await cycle(
        Scenario(request, manifest=manifest_of({contract: ("topic-a",)})),
        environ=environ,
        environment=monitor_env,
        instance_id=instance_id,
    )
    return event


_CONTRADICTION = {
    "ONEX_ENVIRONMENT": "onexenv",
    "KAFKA_ENVIRONMENT": "kafkaenv",
    "KAFKA_INSTANCE_ID": "someone-else",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True], ids=["manifest", "live"])
async def test_the_resolved_environment_wins_over_the_process_environment(
    live: bool,
) -> None:
    event = await _coverage_of(
        "alpha",
        listed_env="kafkaenv",
        monitor_env="kafkaenv",
        environ=_CONTRADICTION,
        live=live,
    )
    assert event.uncovered_topic_count == 0
    assert _by_name(event)["topic_coverage"].status == "HEALTHY"


@pytest.mark.asyncio
async def test_the_configured_environment_is_used_with_nothing_set() -> None:
    event = await _coverage_of(
        "alpha",
        listed_env="cfgenv",
        monitor_env="cfgenv",
        environ={},
        live=False,
    )
    assert event.uncovered_topic_count == 0


@pytest.mark.asyncio
async def test_a_group_id_over_the_kafka_limit_is_the_one_subscribed() -> None:
    name = "long_" + "n" * 240
    base = base_group_of(name)
    assert len(_runtime_effective_id(base, "topic-a")) <= 255
    event = await _coverage_of(
        name, listed_env=GROUP_ENV, monitor_env=GROUP_ENV, environ={}, live=False
    )
    assert event.uncovered_topic_count == 0


@pytest.mark.asyncio
async def test_two_contracts_sharing_one_group_id_leave_its_contract_unknown() -> None:
    names = ("dup", "Dup")
    base = base_group_of("dup")
    assert base_group_of("Dup") == base
    group = ModelExpectedGroup(
        contract_name=base,
        topic="topic-a",
        base_group_id=base,
        effective_group_id=_runtime_effective_id(base, "topic-a"),
    )
    request = _plain(
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(group,),
        awaiting_first_request=names,
    )
    manifest = manifest_of(dict.fromkeys(names, ("topic-a",)))
    event = await cycle(Scenario(request, manifest=manifest))
    assert event.uncovered_topic_count == 1


def test_the_monitor_reads_no_identity_from_the_process_environment() -> None:
    module = inspect.getmodule(ServiceRuntimeHealthMonitor)
    assert module is not None
    source = inspect.getsource(module)
    for name in ("ONEX_ENVIRONMENT", "KAFKA_ENVIRONMENT", "KAFKA_INSTANCE_ID"):
        assert name not in source


@pytest.mark.parametrize("missing", ["attach_verdict", "environment", "instance_id"])
def test_a_missing_argument_is_an_error_at_start(missing: str) -> None:
    given: dict[str, Any] = {
        "attach_verdict": FailingVerdict(),
        "environment": "local",
        "instance_id": None,
    }
    del given[missing]
    build: Any = ServiceRuntimeHealthMonitor
    with pytest.raises(TypeError, match=missing):
        build(event_bus=None, bootstrap_servers="", **given)


def test_no_second_copy_of_the_rule_is_left_in_the_services() -> None:
    services = Path(inspect.getfile(ServiceRuntimeHealthMonitor)).parent
    pattern = re.compile(
        r"def (evaluate_consumer_sync|describe_consumer_sync|_describe_one_group|"
        r"evaluate_dispatch_deadline|_worst|_topic_is_covered_by_legacy_group)\b"
    )
    found = [
        f"{path.name}: {match.group(1)}"
        for path in services.rglob("*.py")
        for match in pattern.finditer(path.read_text(encoding="utf-8"))
    ]
    assert found == []


# --- readings -----------------------------------------------------------------


def _failure(kind: str, text: str) -> ModelAttachReadFailure:
    return ModelAttachReadFailure(error_type=kind, error_text=text)


_FAILED_SOURCES = {
    "broker": {
        "broker_reading": EnumAttachReading.FAILED,
        "broker_failure": _failure("RuntimeError", "broker-text-311"),
        "broker_groups": (),
    },
    "live": {
        "live_reading": EnumAttachReading.FAILED,
        "live_failure": _failure("TimeoutError", "live-text-312"),
    },
    "sync": {
        "sync_reading": EnumAttachReading.FAILED,
        "sync_failure": _failure("OSError", "sync-text-313"),
    },
    "deadline": {
        "deadline_reading": EnumAttachReading.FAILED,
        "deadline_failure": _failure("ValueError", "deadline-text-314"),
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", sorted(_FAILED_SOURCES))
async def test_a_failed_reading_logs_its_type_and_text(
    source: str, caplog: pytest.LogCaptureFixture
) -> None:
    fields = _FAILED_SOURCES[source]
    failure = next(v for k, v in fields.items() if k.endswith("_failure"))
    with caplog.at_level(logging.WARNING):
        await cycle(Scenario(_plain(**fields)))
    formatter = logging.Formatter()
    logged = [
        record.getMessage()
        + (formatter.formatException(record.exc_info) if record.exc_info else "")
        for record in caplog.records
    ]
    assert any(
        failure.error_type in line and failure.error_text in line for line in logged
    ), f"{source}: type and text not in one log record"


@pytest.mark.asyncio
async def test_a_failed_live_read_leaves_discovery_healthy() -> None:
    event = await cycle(Scenario(_plain(**_FAILED_SOURCES["live"])))
    dimensions = _by_name(event)
    assert dimensions["discovery_errors"].status == "HEALTHY"
    assert dimensions["projection_attachment"].status == "DEGRADED"
    assert "TimeoutError" in dimensions["projection_attachment"].detail


@pytest.mark.asyncio
async def test_a_bad_entry_is_an_answer_with_a_malformed_entry() -> None:
    class _Mixed(ScenarioBus):
        def _sync(self) -> tuple[Any, ...]:
            return (sync_group("good-group"), "not a status")

        def _live(self) -> dict[object, str]:
            return {("topic-a", base_group_of("alpha")): "x", "broken": ""}

    scenario = Scenario(_plain(live_reading=EnumAttachReading.ANSWERED))
    event = await cycle(scenario, bus=_Mixed(scenario.request))

    sync = _by_name(event)["consumer_sync"]
    assert sync.status == "DEGRADED"
    assert "malformed sync entries" in sync.detail
    assert "could not be read" not in sync.detail
    assert _by_name(event)["projection_attachment"].status == "DEGRADED"


@pytest.mark.asyncio
async def test_a_deadline_that_answers_nothing_is_a_malformed_entry() -> None:
    class _Empty(ScenarioBus):
        def _deadline(self) -> Any:
            return None

    scenario = Scenario(
        _plain(
            deadline_reading=EnumAttachReading.ANSWERED,
            deadline_status=deadline(0),
        )
    )
    event = await cycle(scenario, bus=_Empty(scenario.request))
    assert _by_name(event)["dispatch_deadline"].status == "DEGRADED"


@pytest.mark.asyncio
async def test_a_coroutine_registry_is_closed_and_not_available() -> None:
    made: list[Any] = []

    async def _registry() -> dict[object, str]:
        return {}

    class _Async(ScenarioBus):
        def _live(self) -> Any:
            made.append(_registry())
            return made[-1]

    scenario = Scenario(_plain(live_reading=EnumAttachReading.ANSWERED))
    event = await cycle(scenario, bus=_Async(scenario.request))

    assert made
    assert all(c.cr_frame is None for c in made), "coroutine left open"
    assert "UNKNOWN" in _by_name(event)["projection_attachment"].detail
    assert _by_name(event)["projection_attachment"].status == "HEALTHY"


@pytest.mark.asyncio
async def test_discovery_failure_asks_coverage_of_no_old_group() -> None:
    scenario = Scenario(_plain())
    monitor = build_monitor(scenario)
    with stubbed_readings(scenario):
        await monitor.run_once()
    scenario.discovery_raises = TimeoutError("discovery")
    with stubbed_readings(scenario):
        event = await monitor.run_once()

    dimensions = _by_name(event)
    assert dimensions["discovery_errors"].status == "CRITICAL"
    assert dimensions["topic_coverage"].detail == (
        "All 0 expected consumer group(s) covered"
    )
    assert event.subscribe_topic_count == 0


# --- a failure of the node ----------------------------------------------------


def _assert_failure_event(event: Any, kind: str, text: str) -> None:
    dimensions = _by_name(event)
    assert event.status == "CRITICAL"
    broken = dimensions["consumer_attach_verdict"]
    assert broken.status == "CRITICAL"
    assert kind in broken.detail
    assert text in broken.detail
    assert "not judged" in broken.detail
    for name in _OTHERS:
        assert name in dimensions, f"reading dimension {name} lost"


@pytest.mark.asyncio
async def test_a_raising_node_ends_the_cycle_critical_and_recovers() -> None:
    projections = (_projection("p1", "topic-a"), _projection("p2", "gone"))
    scenario = Scenario(_plain(projections=projections))
    verdict = FailingVerdict()
    bus = ScenarioBus(scenario.request)
    monitor = build_monitor(scenario, bus=bus, attach_verdict=verdict)

    with stubbed_readings(scenario):
        healthy = await monitor.run_once()
        verdict.failing = RuntimeError("node-text-401")
        broken = await monitor.run_once()
    assert healthy.status != "CRITICAL"
    assert monitor.latest_event is broken
    assert bus.emitted[-1] is broken
    _assert_failure_event(broken, "RuntimeError", "node-text-401")
    assert broken.projection_count == 2, "a known total stays"
    assert broken.unattached_projection_count == 0
    assert broken.empty_consumer_group_count == 0
    assert broken.uncovered_topic_count == 0

    verdict.failing = None
    with stubbed_readings(scenario):
        again = await monitor.run_once()
    assert monitor.latest_event is again
    assert bus.emitted[-1] is again
    assert comparable(again)["status"] == comparable(healthy)["status"]
    assert "consumer_attach_verdict" not in _by_name(again)


@pytest.mark.asyncio
async def test_a_refused_request_ends_like_a_raising_node() -> None:
    scenario = Scenario(_plain())
    monitor = build_monitor(scenario)
    with stubbed_readings(scenario):
        await monitor.run_once()
    # A listing entry whose state is not a text is refused by the request model.
    scenario.snapshots = [ConsumerGroupSnapshot(group_id="g", state=7)]
    with stubbed_readings(scenario):
        event = await monitor.run_once()

    assert monitor.latest_event is event
    assert event.status == "CRITICAL"
    detail = _by_name(event)["consumer_attach_verdict"].detail
    assert "ValidationError" in detail


@pytest.mark.asyncio
async def test_the_failure_event_reaches_the_running_health_check() -> None:
    scenario = Scenario(_plain())
    verdict = FailingVerdict()
    monitor = build_monitor(scenario, attach_verdict=verdict)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    class _Runtime:
        is_running = True

        async def health_check(self) -> dict[str, object]:
            return {"healthy": True, "degraded": False, "is_running": True}

    build: Any = ServiceHealth
    server = build(runtime=_Runtime(), port=port, host="127.0.0.1")
    server.set_runtime_health_provider(lambda: monitor.latest_event)
    await server.start()
    try:
        verdict.failing = RuntimeError("node-text-402")
        with stubbed_readings(scenario):
            await monitor.run_once()
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://127.0.0.1:{port}/health") as response:
                body = await response.text()
    finally:
        await server.stop()
    assert "consumer_attach_verdict" in body
    assert "node-text-402" in body


@pytest.mark.asyncio
async def test_the_log_lines_of_a_bad_cycle_keep_their_prefix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        event = await cycle(Scenario(_plain(broker_groups=())))
    coverage = _by_name(event)["topic_coverage"]
    assert (
        "Runtime health DEGRADED dimension=topic_coverage status=DEGRADED "
        f"detail={coverage.detail}"
    ) in [r.getMessage() for r in caplog.records]


@pytest.mark.asyncio
async def test_a_bus_without_a_registry_is_reported_as_not_available() -> None:
    verdict = FailingVerdict()
    asked: list[Any] = []
    handle = verdict.handle

    def recording(request: Any) -> Any:
        asked.append(request)
        return handle(request)

    with patch.object(verdict, "handle", recording):
        await cycle(Scenario(_plain()), attach_verdict=verdict)

    (request,) = asked
    assert request.live_reading.value == "not_available"
    assert request.sync_reading.value == "answered"
    assert request.deadline_reading.value == "not_available"


@pytest.mark.asyncio
async def test_an_unjudged_cycle_counts_no_unattached_projection() -> None:
    request = _plain(
        live_reading=EnumAttachReading.ANSWERED,
        live_groups=(expected_group("alpha", "topic-a"),),
        projections=(_projection("lost", "gone"),),
    )
    verdict = FailingVerdict()
    verdict.failing = RuntimeError("node-text-402")

    event = await cycle(Scenario(request), attach_verdict=verdict)

    assert event.unattached_projection_count == 0, "the count is the node's"
    assert event.projection_count == 1

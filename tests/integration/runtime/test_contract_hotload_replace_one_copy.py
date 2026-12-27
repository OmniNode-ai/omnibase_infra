# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A sent contract loads through the start-up wiring in one runtime (OMN-28534).

Each case drives the runtime host's own live-materialization method with the
real contract source, the real dispatch engine and the in-memory bus, and a
node contract of the image sent as text.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from omnibase_core.container import ModelONEXContainer
from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers.contract_result_appliers import (
    ResultApplierDerivation,
    StartupWiringInputs,
)
from omnibase_infra.handlers.contract_sent_wiring import parse_as_startup
from omnibase_infra.handlers.handler_ticket_contract_compose import (
    HandlerTicketContractCompose,
)
from omnibase_infra.models.event_bus.model_shutdown_drain_setting import (
    ModelShutdownDrainSetting,
)
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract
from omnibase_infra.runtime.enums.enum_materialization_rejection import (
    EnumMaterializationRejection,
)
from omnibase_infra.runtime.enums.enum_materialization_status import (
    EnumMaterializationStatus,
)
from omnibase_infra.runtime.kafka_contract_source import KafkaContractSource
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
from omnibase_infra.runtime.models.model_dynamic_materialization import (
    ModelDynamicMaterializationResult,
)
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[3]
_IMAGE_CONTRACT = (
    _REPO / "src/omnibase_infra/nodes/node_ticket_contract_compose_effect/contract.yaml"
)


def _contract(suffix: str = "a", **changes: object) -> dict[str, object]:
    """The image's compose node contract, sent under its own name and topics."""
    data = yaml.safe_load(_IMAGE_CONTRACT.read_text(encoding="utf-8"))
    name = f"node_sent_compose_{suffix}"
    command = f"onex.cmd.platform.sent-compose-{suffix}.v1"
    answer = f"onex.evt.platform.sent-compose-{suffix}-completed.v1"
    data.update(name=name, contract_name=name, node_name=name)
    data["event_bus"] = {
        "subscribe_topics": [command],
        "publish_topics": [answer],
    }
    data["terminal_event"] = answer
    data.pop("runtime_profiles", None)
    data.update(changes)
    return data


class _Runtime:
    """One runtime copy: host method, source, frozen engine and bus."""

    def __init__(self) -> None:
        self.bus = EventBusInmemory(environment="test", group="hotload")
        self.engine = MessageDispatchEngine()
        self.engine.freeze()
        self.source = KafkaContractSource(environment="test")
        host = RuntimeHostProcess.__new__(RuntimeHostProcess)
        host._kafka_contract_source = self.source
        host._dispatch_engine = self.engine
        host._event_bus = self.bus
        host._container = None
        host._deployment_topology = None
        self.host = host
        self.answers: list[dict[str, object]] = []

    async def start(self) -> None:
        await self.bus.start()

    def cache(self, data: dict[str, object]) -> bool:
        return self.source.on_contract_registered(
            node_name=str(data["name"]),
            contract_yaml=yaml.safe_dump(data, sort_keys=False),
            correlation_id=uuid4(),
        )

    async def send(self, data: dict[str, object]) -> bool:
        assert self.cache(data), "the sent contract was refused before wiring"
        descriptor = self.source.get_cached_descriptor(str(data["name"]))
        assert descriptor is not None
        return await self.host._materialize_handler_live(
            node_name=str(data["name"]), descriptor=descriptor, correlation_id=uuid4()
        )

    async def load(self, name: str):
        return await self.source.materialize_cached_contract(
            node_name=name,
            dispatch_engine=self.engine,
            event_bus=self.bus,
            environment="test",
        )

    async def command(
        self, data: dict[str, object], *, wait_seconds: float = 5
    ) -> list[dict[str, object]]:
        """Send one command; return what the answer topic got."""
        event_bus = data["event_bus"]
        seen: list[dict[str, object]] = []
        answered = asyncio.Event()

        async def _collect(message: object) -> None:
            seen.append(json.loads(message.value))
            answered.set()

        stop = await self.bus.subscribe(
            topic=event_bus["publish_topics"][0],
            group_id=f"test-{uuid4()}",
            on_message=_collect,
        )
        topic = event_bus["subscribe_topics"][0]
        envelope = ModelEventEnvelope(
            event_type=topic.removeprefix("onex.cmd.").removesuffix(".v1"),
            correlation_id=uuid4(),
            payload={"ticket_ref": "OMN-17427"},
        )
        await self.bus.publish(topic, None, envelope.model_dump_json().encode())
        try:
            await asyncio.wait_for(answered.wait(), timeout=wait_seconds)
        except TimeoutError:
            pass
        await stop()
        return seen


@pytest.fixture
async def runtime(monkeypatch: pytest.MonkeyPatch) -> _Runtime:
    monkeypatch.chdir(_REPO)
    one = _Runtime()
    await one.start()
    yield one
    await one.bus.close()


async def test_no_database_needed_sent_contract_answers_a_command(
    runtime: _Runtime,
) -> None:
    data = _contract()
    assert "db_io" not in data

    assert await runtime.send(data)

    answers = await runtime.command(data)
    assert len(answers) == 1, answers
    assert "contract_yaml" in json.dumps(answers[0])


def _image_contracts() -> list[Path]:
    return sorted((_REPO / "src/omnibase_infra").rglob("contract.yaml"))


def test_no_database_needed_parser_takes_what_startup_takes() -> None:
    """Every node contract start-up accepts is accepted when sent, and reads the same."""
    differences: list[str] = []
    compared = 0
    for path in _image_contracts():
        text = path.read_text(encoding="utf-8")
        boot = _parse_contract(
            contract_path=path,
            entry_point_name="kafka",
            package_name="dynamic",
            package_version="",
        )
        raw = yaml.safe_load(text)
        if "node_type" not in raw or "handler_id" in raw:
            continue
        compared += 1
        source = KafkaContractSource(environment="test")
        if not source.on_contract_registered(
            node_name=boot.name, contract_yaml=text, correlation_id=uuid4()
        ):
            differences.append(f"{path.parent.name}: refused when sent")
            continue
        sent = source._build_materialization_contract(
            boot.name, source.get_cached_descriptor(boot.name), "test"
        )
        for field in ("node_type", "terminal_event", "event_bus", "handler_routing"):
            if getattr(sent, field) != getattr(boot, field):
                differences.append(f"{path.parent.name}: {field}")

    assert compared > 50
    assert differences == []


def test_no_database_needed_handler_contract_takes_a_root_terminal_event() -> None:
    source = KafkaContractSource(environment="test")
    text = yaml.safe_dump(
        {
            "handler_id": "proto.sent",
            "name": "sent",
            "contract_version": {"major": 1, "minor": 0, "patch": 0},
            "descriptor": {"node_archetype": "effect"},
            "input_model": "omnibase_infra.models.TestInput",
            "output_model": "omnibase_infra.models.TestOutput",
            "terminal_event": "onex.evt.platform.sent-completed.v1",
        }
    )
    assert source.on_contract_registered(
        node_name="proto.sent", contract_yaml=text, correlation_id=uuid4()
    )


async def test_no_database_needed_activation_without_subscriptions_is_named(
    runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    data = _contract("quiet")
    data["event_bus"] = {
        "subscribe_topics": [],
        "publish_topics": data["event_bus"]["publish_topics"],
    }

    assert not await runtime.send(data)

    result = await runtime.load("node_sent_compose_quiet")
    assert result.reason is EnumMaterializationRejection.NO_SUBSCRIPTIONS
    assert "no_subscriptions" in caplog.text


async def test_no_database_needed_contract_without_event_bus_keeps_its_path(
    runtime: _Runtime,
) -> None:
    data = _contract("local")
    del data["event_bus"]
    reached: list[str] = []

    async def _never(*args: object, **kwargs: object) -> None:
        reached.append("startup wiring")

    runtime.source.materialize_cached_contract = _never
    assert runtime.cache(data)
    runtime.host._handlers = {}
    await runtime.host._materialize_handler_live(
        node_name=str(data["name"]),
        descriptor=runtime.source.get_cached_descriptor(str(data["name"])),
        correlation_id=uuid4(),
    )

    assert reached == []


async def test_no_database_needed_failed_first_wire_leaves_nothing(
    runtime: _Runtime,
) -> None:
    """One subscribe fails: no dispatcher, route, subscription or reservation stays."""
    data = _contract("broken")
    second = "onex.cmd.platform.sent-compose-second.v1"
    data["event_bus"]["subscribe_topics"].append(second)
    subscribe = runtime.bus.subscribe
    stopped: list[str] = []

    async def _fail_one(*args: object, **kwargs: object):
        if kwargs["topic"] == second:
            raise RuntimeError("subscribe refused")
        await asyncio.sleep(0.05)
        handle = await subscribe(*args, **kwargs)
        inner = handle.stop

        async def _stop() -> None:
            stopped.append(str(kwargs["topic"]))
            await inner()

        object.__setattr__(handle, "stop", _stop)
        return handle

    runtime.bus.subscribe = _fail_one
    assert not await runtime.send(data)
    runtime.bus.subscribe = subscribe

    assert runtime.engine.dispatcher_count == 0
    assert runtime.engine.route_count == 0
    assert stopped == [data["event_bus"]["subscribe_topics"][0]]
    assert runtime.source._materialized_contracts == set()

    fixed = _contract("broken")
    assert await runtime.send(fixed)
    assert len(await runtime.command(fixed)) == 1


async def test_no_database_needed_handler_that_cannot_start_then_corrected(
    runtime: _Runtime,
) -> None:
    data = _contract("start")
    data["handler_routing"]["handlers"][0]["handler"]["name"] = "HandlerMissing"

    assert not await runtime.send(data)
    assert runtime.engine.dispatcher_count == 0

    assert await runtime.send(_contract("start"))
    assert len(await runtime.command(_contract("start"))) == 1


async def test_no_database_needed_same_version_loads_once(runtime: _Runtime) -> None:
    data = _contract("same")
    assert await runtime.send(data)

    result = await runtime.load("node_sent_compose_same")

    assert result.status is EnumMaterializationStatus.ALREADY_MATERIALIZED
    assert runtime.engine.dispatcher_count == 1
    assert len(await runtime.command(data)) == 1


async def test_no_database_needed_changed_version_is_refused_and_old_answers(
    runtime: _Runtime,
) -> None:
    old = _contract("ver")
    assert await runtime.send(old)

    new = _contract("ver", contract_version={"major": 1, "minor": 1, "patch": 0})
    assert not await runtime.send(new)
    result = await runtime.load("node_sent_compose_ver")

    assert result.reason is EnumMaterializationRejection.VERSION_CONFLICT
    assert runtime.engine.dispatcher_count == 1
    assert len(await runtime.command(old)) == 1


async def test_no_database_needed_second_name_cannot_take_a_loaded_one_down(
    runtime: _Runtime,
) -> None:
    """A failed wire releases only what it added, never a peer's registrations."""
    assert await runtime.send(_contract("keep"))
    broken = _contract("other")
    broken["handler_routing"]["handlers"][0]["handler"]["name"] = "HandlerMissing"
    assert not await runtime.send(broken)

    assert runtime.engine.dispatcher_count == 1
    assert len(await runtime.command(_contract("keep"))) == 1


async def test_no_database_needed_another_profiles_contract_is_refused(
    runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("RUNTIME_PROFILE", "main")
    data = _contract("elsewhere", runtime_profiles=["effects"])

    assert not await runtime.send(data)

    assert "profile_mismatch" in caplog.text
    assert runtime.engine.dispatcher_count == 0


async def test_no_database_needed_on_a_runtime_bound_to_named_nodes(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node selection names what boots; it does not refuse a sent contract."""
    monkeypatch.setenv("ONEX_RUNTIME_NODE_SELECTION", "node_something_else")
    data = _contract("selected")

    assert await runtime.send(data)
    assert len(await runtime.command(data)) == 1


async def test_no_database_needed_duplicate_of_a_pending_load_is_told_pending(
    runtime: _Runtime,
) -> None:
    data = _contract("slow")
    subscribe = runtime.bus.subscribe
    reached, release = asyncio.Event(), asyncio.Event()

    async def _held(*args: object, **kwargs: object):
        reached.set()
        await release.wait()
        raise RuntimeError("subscribe refused")

    runtime.bus.subscribe = _held
    assert runtime.cache(data)
    first = asyncio.create_task(runtime.load("node_sent_compose_slow"))
    await asyncio.wait_for(reached.wait(), timeout=5)

    duplicate = await runtime.load("node_sent_compose_slow")
    release.set()

    assert duplicate.status is EnumMaterializationStatus.PENDING
    assert (await first).status is EnumMaterializationStatus.REJECTED
    runtime.bus.subscribe = subscribe
    assert await runtime.send(data)
    loaded = await runtime.load("node_sent_compose_slow")
    assert loaded.status is EnumMaterializationStatus.ALREADY_MATERIALIZED


async def test_no_database_needed_cancelled_load_releases_and_retry_answers(
    runtime: _Runtime,
) -> None:
    data = _contract("cancel")
    subscribe = runtime.bus.subscribe
    reached = asyncio.Event()

    async def _never_returns(*args: object, **kwargs: object):
        reached.set()
        await asyncio.sleep(0.2)
        return await subscribe(*args, **kwargs)

    runtime.bus.subscribe = _never_returns
    assert runtime.cache(data)
    first = asyncio.create_task(runtime.load("node_sent_compose_cancel"))
    await asyncio.wait_for(reached.wait(), timeout=5)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    runtime.bus.subscribe = subscribe

    assert runtime.source._materialized_contracts == set()
    assert runtime.engine.dispatcher_count == 0
    assert await runtime.send(data)
    assert len(await runtime.command(data)) == 1


async def test_no_database_needed_subscriber_without_a_bus_is_refused_by_name(
    runtime: _Runtime,
) -> None:
    data = _contract("nobus")
    assert runtime.cache(data)

    result = await runtime.source.materialize_cached_contract(
        node_name="node_sent_compose_nobus",
        dispatch_engine=runtime.engine,
        event_bus=None,
        environment="test",
    )

    assert result.status is EnumMaterializationStatus.REJECTED
    assert result.reason is EnumMaterializationRejection.NO_EVENT_BUS
    assert runtime.engine.dispatcher_count == 0
    assert await runtime.send(data)
    assert len(await runtime.command(data)) == 1


async def test_no_database_needed_cleanup_goes_on_when_a_stop_raises(
    runtime: _Runtime,
) -> None:
    data = _contract("sticky")
    first = data["event_bus"]["subscribe_topics"][0]
    second = "onex.cmd.platform.sent-compose-sticky-second.v1"
    third = "onex.cmd.platform.sent-compose-sticky-third.v1"
    data["event_bus"]["subscribe_topics"] += [second, third]
    subscribe = runtime.bus.subscribe
    stopped: list[str] = []

    async def _sticky(*args: object, **kwargs: object):
        if kwargs["topic"] == third:
            await asyncio.sleep(0.05)
            raise RuntimeError("subscribe refused")
        handle = await subscribe(*args, **kwargs)
        inner = handle.stop

        async def _stop() -> None:
            stopped.append(str(kwargs["topic"]))
            await inner()
            raise RuntimeError("stop refused")

        object.__setattr__(handle, "stop", _stop)
        return handle

    runtime.bus.subscribe = _sticky
    assert runtime.cache(data)
    result = await runtime.load("node_sent_compose_sticky")
    runtime.bus.subscribe = subscribe

    assert result.status is EnumMaterializationStatus.REJECTED
    assert sorted(stopped) == sorted([first, second])
    assert first in result.detail and second in result.detail
    assert runtime.engine.dispatcher_count == 0
    assert runtime.engine.route_count == 0
    assert await runtime.send(_contract("sticky"))
    assert len(await runtime.command(_contract("sticky"))) == 1


async def test_no_database_needed_refusal_says_why_a_handler_cannot_start(
    runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    data = _contract("why")
    data["handler_routing"]["handlers"][0]["handler"]["name"] = "HandlerMissing"

    assert not await runtime.send(data)
    result = await runtime.load("node_sent_compose_why")

    assert result.reason is EnumMaterializationRejection.WIRING_FAILED
    assert "HandlerMissing" in result.detail
    assert "HandlerMissing" in caplog.text


async def test_no_database_needed_sent_load_is_wired_with_the_startup_objects(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host hands on start-up's own appliers and dependencies, not copies."""
    from omnibase_infra.handlers.contract_result_appliers import StartupWiringInputs
    from omnibase_infra.runtime.auto_wiring import handler_wiring

    applier = object()
    dependencies: dict[str, dict[str, object]] = {"HandlerElsewhere": {}}
    runtime.host._sent_wiring_inputs = StartupWiringInputs(
        result_appliers={"node_elsewhere": applier},
        explicit_dependencies=dependencies,
    )
    seen: dict[str, object] = {}
    wire = handler_wiring.wire_from_manifest

    async def _spy(*args: object, **kwargs: object):
        seen.update(kwargs)
        return await wire(*args, **kwargs)

    monkeypatch.setattr(handler_wiring, "wire_from_manifest", _spy)

    assert await runtime.send(_contract("objects"))

    assert seen["materialized_explicit_dependencies"] is dependencies
    assert seen["result_appliers_by_contract"]["node_elsewhere"] is applier


async def test_no_database_needed_sent_contract_derives_its_published_applier() -> None:
    """A contract not in the boot manifest gets the applier start-up would build."""
    from omnibase_infra.handlers.contract_result_appliers import (
        ResultApplierDerivation,
        StartupWiringInputs,
    )

    path = (
        _REPO
        / "src/omnibase_infra/nodes/node_artifact_reconciliation_orchestrator/contract.yaml"
    )
    contract = _parse_contract(
        contract_path=path,
        entry_point_name="kafka",
        package_name="dynamic",
        package_version="",
    )
    held = object()
    inputs = StartupWiringInputs(
        result_appliers={"node_elsewhere": held},
        derivation=ResultApplierDerivation(
            event_bus=EventBusInmemory(environment="test", group="derive"),
            container=None,
            database_dsn="",
            output_topic="onex.evt.platform.derive-output.v1",
            correlation_id=uuid4(),
            is_raw_event_projection=lambda contract: False,
            build_effect_handler=lambda ref: None,
        ),
    )

    appliers = await inputs.appliers_for(contract)

    assert contract.name in appliers
    assert appliers["node_elsewhere"] is held
    assert contract.name not in inputs.result_appliers


def test_no_database_needed_kernel_hands_the_host_what_it_wired_with() -> None:
    """The composition root passes the very names it gave the start-up wiring."""
    tree = ast.parse(
        (_REPO / "src/omnibase_infra/runtime/service_kernel.py").read_text("utf-8")
    )
    calls: dict[str, dict[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls[node.func.id] = {
                k.arg: ast.unparse(k.value) for k in node.keywords if k.arg
            }

    boot = calls["wire_from_manifest"]
    held = calls["StartupWiringInputs"]
    assert held["result_appliers"] == boot["result_appliers_by_contract"]
    assert held["explicit_dependencies"] == boot[
        "materialized_explicit_dependencies"
    ].strip("()")
    assert calls["RuntimeHostProcess"]["sent_wiring_inputs"] == "sent_wiring_inputs"


_STORE_LIMIT_SECONDS = 0.2


@pytest.fixture
def stored_stop_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings store holds the limit of a subscription's stop."""

    async def _read(
        cls: type[ModelShutdownDrainSetting], *args: object, **kwargs: object
    ) -> ModelShutdownDrainSetting:
        return cls(drain_seconds=_STORE_LIMIT_SECONDS)

    monkeypatch.setattr(ModelShutdownDrainSetting, "read", classmethod(_read))


def _two_topics(suffix: str) -> tuple[dict[str, object], str]:
    """A sent contract with a second command topic; return it and that topic."""
    data = _contract(suffix)
    second = f"onex.cmd.platform.sent-compose-{suffix}-second.v1"
    data["event_bus"]["subscribe_topics"].append(second)
    return data, second


async def _fail_first_load(
    runtime: _Runtime,
    data: dict[str, object],
    second: str,
    stop_of: Callable[[Callable[[], Awaitable[None]]], Callable[[], Awaitable[None]]],
) -> ModelDynamicMaterializationResult:
    """Load ``data``: ``second`` fails, the first topic's stop is ``stop_of``'s."""
    subscribe = runtime.bus.subscribe

    async def _subscribe(*args: object, **kwargs: object):
        if kwargs["topic"] == second:
            await asyncio.sleep(0.05)
            raise RuntimeError("subscribe refused")
        handle = await subscribe(*args, **kwargs)
        object.__setattr__(handle, "stop", stop_of(handle.stop))
        return handle

    runtime.bus.subscribe = _subscribe
    assert runtime.cache(data)
    try:
        return await asyncio.wait_for(runtime.load(str(data["name"])), timeout=5)
    finally:
        runtime.bus.subscribe = subscribe


async def _answers_after_failure_and_retry(
    runtime: _Runtime, suffix: str
) -> tuple[int, int]:
    """Count answers to a command before the retry, and after it."""
    data = _contract(suffix)
    before = len(await runtime.command(data, wait_seconds=0.5))
    assert await runtime.send(data)
    return before, len(await runtime.command(data))


async def test_no_database_needed_stop_raising_before_it_unsubscribes(
    runtime: _Runtime,
) -> None:
    data, second = _two_topics("raisebefore")

    def _stop_of(inner: Callable[[], Awaitable[None]]):
        async def _stop() -> None:
            raise RuntimeError("stop refused")

        return _stop

    result = await _fail_first_load(runtime, data, second, _stop_of)

    assert result.status is EnumMaterializationStatus.REJECTED
    assert data["event_bus"]["subscribe_topics"][0] in result.detail
    assert await _answers_after_failure_and_retry(runtime, "raisebefore") == (0, 1)


async def test_no_database_needed_stop_raising_after_it_unsubscribes(
    runtime: _Runtime,
) -> None:
    data, second = _two_topics("raiseafter")

    def _stop_of(inner: Callable[[], Awaitable[None]]):
        async def _stop() -> None:
            await inner()
            raise RuntimeError("stop refused")

        return _stop

    result = await _fail_first_load(runtime, data, second, _stop_of)

    assert result.status is EnumMaterializationStatus.REJECTED
    assert await _answers_after_failure_and_retry(runtime, "raiseafter") == (0, 1)


async def test_no_database_needed_stop_that_never_returns_is_left_at_the_limit(
    runtime: _Runtime, stored_stop_limit: None
) -> None:
    """The load answers at the stored limit; the late stop finishes afterwards."""
    data, second = _two_topics("hang")
    release = asyncio.Event()
    finished = asyncio.Event()

    def _stop_of(inner: Callable[[], Awaitable[None]]):
        async def _stop() -> None:
            await release.wait()
            await inner()
            finished.set()

        return _stop

    result = await _fail_first_load(runtime, data, second, _stop_of)

    assert result.status is EnumMaterializationStatus.REJECTED
    assert data["event_bus"]["subscribe_topics"][0] in result.detail
    assert not finished.is_set()
    assert await _answers_after_failure_and_retry(runtime, "hang") == (0, 1)
    release.set()
    await asyncio.wait_for(finished.wait(), timeout=5)
    assert len(await runtime.command(_contract("hang"))) == 1


async def test_no_database_needed_retry_after_a_finished_late_stop(
    runtime: _Runtime, stored_stop_limit: None
) -> None:
    data, second = _two_topics("late")
    finished = asyncio.Event()

    def _stop_of(inner: Callable[[], Awaitable[None]]):
        async def _stop() -> None:
            await asyncio.sleep(_STORE_LIMIT_SECONDS * 3)
            await inner()
            finished.set()

        return _stop

    await _fail_first_load(runtime, data, second, _stop_of)
    await asyncio.wait_for(finished.wait(), timeout=5)

    assert await _answers_after_failure_and_retry(runtime, "late") == (0, 1)


async def test_no_database_needed_first_stop_fails_and_second_succeeds(
    runtime: _Runtime,
) -> None:
    data, second = _two_topics("onefails")
    third = "onex.cmd.platform.sent-compose-onefails-third.v1"
    data["event_bus"]["subscribe_topics"].insert(1, third)
    first = data["event_bus"]["subscribe_topics"][0]
    subscribe = runtime.bus.subscribe
    stopped: list[str] = []

    async def _subscribe(*args: object, **kwargs: object):
        if kwargs["topic"] == second:
            await asyncio.sleep(0.05)
            raise RuntimeError("subscribe refused")
        handle = await subscribe(*args, **kwargs)
        inner = handle.stop

        async def _stop() -> None:
            if kwargs["topic"] == first:
                raise RuntimeError("stop refused")
            await inner()
            stopped.append(str(kwargs["topic"]))

        object.__setattr__(handle, "stop", _stop)
        return handle

    runtime.bus.subscribe = _subscribe
    assert runtime.cache(data)
    result = await runtime.load(str(data["name"]))
    runtime.bus.subscribe = subscribe

    assert stopped == [third]
    assert first in result.detail and third not in result.detail
    assert await _answers_after_failure_and_retry(runtime, "onefails") == (0, 1)


async def test_no_database_needed_load_cancelled_with_a_stop_that_raises(
    runtime: _Runtime,
) -> None:
    data, second = _two_topics("midway")
    subscribe = runtime.bus.subscribe
    reached = asyncio.Event()

    async def _subscribe(*args: object, **kwargs: object):
        if kwargs["topic"] == second:
            reached.set()
            await asyncio.sleep(0.2)
            raise RuntimeError("subscribe refused")
        handle = await subscribe(*args, **kwargs)

        async def _stop() -> None:
            raise RuntimeError("stop refused")

        object.__setattr__(handle, "stop", _stop)
        return handle

    runtime.bus.subscribe = _subscribe
    assert runtime.cache(data)
    load = asyncio.create_task(runtime.load(str(data["name"])))
    await asyncio.wait_for(reached.wait(), timeout=5)
    load.cancel()
    with pytest.raises(asyncio.CancelledError):
        await load
    runtime.bus.subscribe = subscribe

    assert await _answers_after_failure_and_retry(runtime, "midway") == (0, 1)


async def test_no_database_needed_wiring_starts_no_handler_to_shut_down(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start-up wiring calls neither lifecycle method, so none is left running."""
    calls: list[str] = []

    async def _initialize(self: object, *args: object) -> None:
        calls.append("initialize")

    async def _shutdown(self: object) -> None:
        calls.append("shutdown")
        raise RuntimeError("shutdown refused")

    monkeypatch.setattr(
        HandlerTicketContractCompose, "initialize", _initialize, raising=False
    )
    monkeypatch.setattr(
        HandlerTicketContractCompose, "shutdown", _shutdown, raising=False
    )
    data, second = _two_topics("lifecycle")

    await _fail_first_load(runtime, data, second, lambda inner: inner)

    assert await _answers_after_failure_and_retry(runtime, "lifecycle") == (0, 1)
    assert calls == []


def test_no_database_needed_kept_contract_text_is_never_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second reader of one text's file must not catch it half written."""
    text = yaml.safe_dump(_contract("whole"), sort_keys=False)
    path = parse_as_startup(text).contract_path
    replace = os.replace
    seen: list[tuple[str, str]] = []

    def _spy(source: str, target: Path) -> None:
        seen.append((Path(source).read_text("utf-8"), target.read_text("utf-8")))
        replace(source, target)

    monkeypatch.setattr(os, "replace", _spy)
    parse_as_startup(text)

    assert seen == [(text, text)]
    assert [item.name for item in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize("shutdown_raises", [False, True])
async def test_no_database_needed_started_effect_handler_is_shut_down_once(
    runtime: _Runtime, shutdown_raises: bool
) -> None:
    """An effect handler started for a sent contract is not left by a failed load."""
    calls: list[str] = []

    class _Effect:
        async def initialize(self, config: dict[str, object]) -> None:
            calls.append("initialize")

        async def handle(self, envelope: object) -> None:
            return None

        async def shutdown(self) -> None:
            calls.append("shutdown")
            if shutdown_raises:
                raise RuntimeError("shutdown refused")

    data, second = _two_topics("effect")
    data.pop("published_events", None)
    data["intent_consumption"] = {"intent_routing_table": {"sent.effect": data["name"]}}
    runtime.host._sent_wiring_inputs = None
    inputs = StartupWiringInputs(
        derivation=ResultApplierDerivation(
            event_bus=runtime.bus,
            container=ModelONEXContainer(),
            database_dsn="unused",
            output_topic=data["event_bus"]["publish_topics"][0],
            correlation_id=uuid4(),
            is_raw_event_projection=lambda contract: True,
            build_effect_handler=lambda ref: _Effect(),
        )
    )
    subscribe = runtime.bus.subscribe

    async def _refuse_second(*args: object, **kwargs: object):
        if kwargs["topic"] == second:
            raise RuntimeError("subscribe refused")
        return await subscribe(*args, **kwargs)

    runtime.bus.subscribe = _refuse_second
    assert runtime.cache(data)
    result = await runtime.source.materialize_cached_contract(
        node_name=str(data["name"]),
        dispatch_engine=runtime.engine,
        event_bus=runtime.bus,
        environment="test",
        startup_inputs=inputs,
    )
    runtime.bus.subscribe = subscribe

    assert result.status is EnumMaterializationStatus.REJECTED
    assert calls == ["initialize", "shutdown"]
    assert await _answers_after_failure_and_retry(runtime, "effect") == (0, 1)
    assert calls == ["initialize", "shutdown"]

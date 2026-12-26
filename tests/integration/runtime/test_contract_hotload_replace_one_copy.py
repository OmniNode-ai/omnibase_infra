# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A sent contract loads through the start-up wiring in one runtime (OMN-28534).

Each case drives the runtime host's own live-materialization method with the
real contract source, the real dispatch engine and the in-memory bus, and a
node contract of the image sent as text.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.runtime.auto_wiring.discovery import _parse_contract
from omnibase_infra.runtime.enums.enum_materialization_rejection import (
    EnumMaterializationRejection,
)
from omnibase_infra.runtime.enums.enum_materialization_status import (
    EnumMaterializationStatus,
)
from omnibase_infra.runtime.kafka_contract_source import KafkaContractSource
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine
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

    async def command(self, data: dict[str, object]) -> list[dict[str, object]]:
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
            await asyncio.wait_for(answered.wait(), timeout=5)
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

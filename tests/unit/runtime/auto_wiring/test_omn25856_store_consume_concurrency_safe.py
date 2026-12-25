# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25856 AC18: a settings store that gives no number never costs a consumer.

With no record or no entry a node keeps the number it works with today. A refused
or silent store, and an entry that does not validate, leave the last number read,
else the contract's, and write one named error. A silent store is waited for once.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.handlers import handler_consume_bound
from omnibase_infra.handlers.handler_consume_bound import (
    CONSUME_CONCURRENCY_OVERLAY_ID,
    HandlerConsumeBound,
)
from omnibase_infra.models.event_bus.model_consume_bound_request import (
    ModelConsumeBoundRequest,
)
from omnibase_infra.models.operational_timeouts import TIMEOUTS
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.models.model_auto_wiring_manifest import (
    ModelAutoWiringManifest,
)
from omnibase_infra.runtime.auto_wiring.models.model_contract_version import (
    ModelContractVersion,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_infra.runtime.auto_wiring.models.model_event_bus_wiring import (
    ModelEventBusWiring,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_ref import ModelHandlerRef
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing import (
    ModelHandlerRouting,
)
from omnibase_infra.runtime.auto_wiring.models.model_handler_routing_entry import (
    ModelHandlerRoutingEntry,
)
from omnibase_infra.runtime.message_dispatch_engine import MessageDispatchEngine

pytestmark = pytest.mark.unit

NODES = ("node_delegate_skill_orchestrator", "node_llm_delegation_call_effect")
SUBSCRIBE_TOPIC = "onex.cmd.omnibase-infra.delegation-inference-request.v1"
PUBLISH_TOPIC = "onex.evt.omnibase-infra.inference-response.v1"
CONTRACT_BOUND = 3
STORED_BOUND = 5
CREDENTIAL_INPUT = "ONEX_SETTINGS_STORE_" + "PASSWORD"
CREDENTIAL_VALUE = "fixture-credential"
ENVIRON = {
    "ONEX_SETTINGS_STORE_KIND": "store_fake",
    "ONEX_SETTINGS_STORE_ADDRESS": "store-address",
    CREDENTIAL_INPUT: CREDENTIAL_VALUE,
}
# The test's own short stand-in for the declared database query wait.
SHORT_WAIT_SECONDS = 0.2
ERROR_NAME = "ConsumeConcurrencyStoreError"


class _Store:
    """A store that answers, refuses the login, or never answers."""

    def __init__(self) -> None:
        self.record: Mapping[str, Any] | None = None
        self.failure: Exception | None = None
        self.silent = False
        self.reads = 0

    async def read_current(self, overlay_id: str) -> Mapping[str, Any] | None:
        self.reads += 1
        await asyncio.sleep(0)
        if self.silent:
            await asyncio.Event().wait()
        if self.failure is not None:
            raise self.failure
        return self.record

    def holds(self, entries: Mapping[str, object]) -> None:
        self.record = {
            "overlay_id": CONSUME_CONCURRENCY_OVERLAY_ID,
            "document": dict(entries),
        }

    def refuses(self) -> None:
        self.failure = PermissionError(f"login refused for {CREDENTIAL_VALUE}")


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> _Store:
    fake = _Store()
    backend = SimpleNamespace(
        spec=SimpleNamespace(
            kind="store_fake",
            inputs=("ONEX_SETTINGS_STORE_ADDRESS",),
            secrets=(CREDENTIAL_INPUT,),
        ),
        build=lambda inputs, secrets: fake,
    )

    def _points(*, group: str, name: str) -> tuple[SimpleNamespace, ...]:
        return (SimpleNamespace(load=lambda: lambda: backend),)

    monkeypatch.setattr(handler_consume_bound, "entry_points", _points)
    monkeypatch.setattr(
        handler_consume_bound,
        "TIMEOUTS",
        TIMEOUTS.model_copy(update={"database_query_seconds": SHORT_WAIT_SECONDS}),
        raising=False,
    )
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)
    return fake


def _contract_file(tmp_path: Path, node: str) -> Path:
    path = tmp_path / f"{node}.yaml"
    path.write_text(
        f"""
name: {node}
node_type: EFFECT_GENERIC
contract_version: 1.0.0
description: fixture
event_bus:
  subscribe_topics:
    - {SUBSCRIBE_TOPIC}
  publish_topics:
    - {PUBLISH_TOPIC}
consume_concurrency:
  max_in_flight_records: {CONTRACT_BOUND}
""",
        encoding="utf-8",
    )
    return path


class _RecordingBus(EventBusInmemory):
    """The real in-memory bus, recording what wiring asks of it."""

    def __init__(self) -> None:
        super().__init__(environment="test", group="omn25856-safe")
        self.calls: list[tuple[str, str, int | None]] = []

    def declare_consume_concurrency(
        self, *, topic: str, group_id: str, max_in_flight_records: int
    ) -> None:
        self.calls.append(("declare", topic, max_in_flight_records))

    async def subscribe(self, *args: Any, **kwargs: Any) -> Any:
        topic = kwargs.get("topic") or (args[0] if args else "")
        self.calls.append(("subscribe", str(topic), None))
        return await super().subscribe(*args, **kwargs)


class _Handler:
    async def handle(self, request: object) -> object:
        return request


async def _attach(tmp_path: Path, node: str) -> int:
    """Wire one node through the manifest path; its consumer must attach."""
    contract = ModelDiscoveredContract(
        name=node,
        node_type="EFFECT_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=_contract_file(tmp_path, node),
        entry_point_name=node,
        package_name="omnibase_infra",
        event_bus=ModelEventBusWiring(
            subscribe_topics=(SUBSCRIBE_TOPIC,),
            publish_topics=(PUBLISH_TOPIC,),
        ),
        handler_routing=ModelHandlerRouting(
            routing_strategy="payload_type_match",
            handlers=(
                ModelHandlerRoutingEntry(
                    handler=ModelHandlerRef(name="_Handler", module=__name__),
                    event_model=None,
                ),
            ),
        ),
    )
    bus = _RecordingBus()
    with patch(
        "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
        return_value=_Handler,
    ):
        await wire_from_manifest(
            ModelAutoWiringManifest(contracts=(contract,)),
            MessageDispatchEngine(),
            event_bus=bus,
            environment="local",
        )
    assert [call[0] for call in bus.calls] == ["declare", "subscribe"]
    bound = bus.calls[0][2]
    assert bound is not None
    return bound


async def _bound(tmp_path: Path, node: str) -> int:
    result = await HandlerConsumeBound(environ=ENVIRON).handle(
        ModelConsumeBoundRequest(
            contract_key=node, contract_path=_contract_file(tmp_path, node)
        )
    )
    return result.max_in_flight_records


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR and ERROR_NAME in record.getMessage()
    ]
    assert not any(CREDENTIAL_VALUE in message for message in messages)
    return messages


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_no_record_keeps_the_contract_number(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    assert _errors(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_no_entry_keeps_the_contract_number(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.holds({"node_other_effect": {"max_in_flight_records": STORED_BOUND}})

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    assert _errors(caplog) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_refused_login_at_start_attaches_with_the_contract_number(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.refuses()

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    (message,) = _errors(caplog)
    assert "PermissionError" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_refused_login_keeps_the_last_number_read(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.holds({node: {"max_in_flight_records": STORED_BOUND}})
    assert await _attach(tmp_path, node) == STORED_BOUND
    store.refuses()

    assert await _attach(tmp_path, node) == STORED_BOUND
    assert len(_errors(caplog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_silent_store_at_start_attaches_with_the_contract_number(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.silent = True

    async with asyncio.timeout(SHORT_WAIT_SECONDS * 10):
        assert await _attach(tmp_path, node) == CONTRACT_BOUND
    (message,) = _errors(caplog)
    assert "TimeoutError" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_silent_store_keeps_the_last_number_read(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.holds({node: {"max_in_flight_records": STORED_BOUND}})
    assert await _attach(tmp_path, node) == STORED_BOUND
    store.silent = True

    async with asyncio.timeout(SHORT_WAIT_SECONDS * 10):
        assert await _attach(tmp_path, node) == STORED_BOUND
    assert len(_errors(caplog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_silent_store_is_waited_for_once_not_once_per_contract(
    tmp_path: Path,
    store: _Store,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
) -> None:
    store.silent = True
    # Count the bounded waits, not wall time: a loaded runner is slow to parse
    # forty contract files whether or not any attach waits on the store.
    waits = 0
    bounded_wait = asyncio.wait

    async def _counting_wait(*args: Any, **kwargs: Any) -> Any:
        nonlocal waits
        waits += 1
        return await bounded_wait(*args, **kwargs)

    monkeypatch.setattr(handler_consume_bound.asyncio, "wait", _counting_wait)

    async with asyncio.timeout(SHORT_WAIT_SECONDS * 50):
        first = await asyncio.gather(*(_bound(tmp_path, node) for _ in range(20)))
        assert waits == 20
        later = [await _bound(tmp_path, f"{node}_{n}") for n in range(20)]

    assert [*first, *later] == [CONTRACT_BOUND] * 40
    assert waits == 20
    assert len(_errors(caplog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_store_that_answers_again_is_read_again(
    tmp_path: Path, store: _Store, node: str
) -> None:
    store.holds({node: {"max_in_flight_records": STORED_BOUND}})
    store.silent = True
    async with asyncio.timeout(SHORT_WAIT_SECONDS * 10):
        assert await _bound(tmp_path, node) == CONTRACT_BOUND
    store.silent = False

    # This attach does not wait on a store last found silent; its read lands after.
    await _bound(tmp_path, node)
    await asyncio.sleep(SHORT_WAIT_SECONDS / 4)

    assert await _bound(tmp_path, node) == STORED_BOUND


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
@pytest.mark.parametrize(
    "entry", [4, {}, {"max_in_flight_records": 0}, {"max_in_flight_records": "x"}]
)
async def test_an_invalid_entry_keeps_the_contract_number(
    tmp_path: Path,
    store: _Store,
    caplog: pytest.LogCaptureFixture,
    node: str,
    entry: object,
) -> None:
    other = next(name for name in NODES if name != node)
    store.holds({node: entry, other: {"max_in_flight_records": STORED_BOUND}})

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    assert await _attach(tmp_path, other) == STORED_BOUND
    (message,) = _errors(caplog)
    assert node in message


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_an_invalid_entry_keeps_the_last_number_read(
    tmp_path: Path, store: _Store, node: str
) -> None:
    store.holds({node: {"max_in_flight_records": STORED_BOUND}})
    assert await _attach(tmp_path, node) == STORED_BOUND
    store.holds({node: {"max_in_flight_records": 0}})

    assert await _attach(tmp_path, node) == STORED_BOUND


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_record_with_no_document_attaches_with_the_contract_number(
    tmp_path: Path, store: _Store, caplog: pytest.LogCaptureFixture, node: str
) -> None:
    store.record = {"overlay_id": CONSUME_CONCURRENCY_OVERLAY_ID}

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    assert len(_errors(caplog)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_store_that_cannot_be_built_attaches_with_the_contract_number(
    tmp_path: Path,
    store: _Store,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
) -> None:
    monkeypatch.delenv(CREDENTIAL_INPUT)

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    (message,) = _errors(caplog)
    assert CREDENTIAL_INPUT in message


class _BackendLoginError(Exception):
    """A backend's own error type, as a refused login at build raises."""


@pytest.mark.asyncio
@pytest.mark.parametrize("node", NODES)
async def test_a_login_refused_at_build_attaches_with_the_contract_number(
    tmp_path: Path,
    store: _Store,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    node: str,
) -> None:
    def _refuse(inputs: object, secrets: object) -> _Store:
        raise _BackendLoginError(f"login refused for {CREDENTIAL_VALUE}")

    backend = SimpleNamespace(
        spec=SimpleNamespace(
            kind="store_fake",
            inputs=("ONEX_SETTINGS_STORE_ADDRESS",),
            secrets=(CREDENTIAL_INPUT,),
        ),
        build=_refuse,
    )
    monkeypatch.setattr(
        handler_consume_bound,
        "entry_points",
        lambda *, group, name: (SimpleNamespace(load=lambda: lambda: backend),),
    )

    assert await _attach(tmp_path, node) == CONTRACT_BOUND
    (message,) = _errors(caplog)
    assert "_BackendLoginError" in message

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-25856 AC17: a node's in-flight bound comes from the settings store.

The record is the overlay ``runtime_consume_concurrency``. With no record a node
keeps the bound it had (its contract's, else one at a time). A declared store that
gives no usable answer is a named error in the log, and the node keeps its bound
(AC18, in place of AC17's last clause).
"""

from __future__ import annotations

import asyncio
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

NODE = "node_omn25856_effect"
SUBSCRIBE_TOPIC = "onex.cmd.omnibase-infra.delegation-inference-request.v1"
PUBLISH_TOPIC = "onex.evt.omnibase-infra.inference-response.v1"
DECLARATION = "consume_concurrency:\n  max_in_flight_records: 3\n"
# The name of the store kind's second input, and a stand-in for its value.
CREDENTIAL_INPUT = "ONEX_SETTINGS_STORE_" + "PASSWORD"
CREDENTIAL_VALUE = "fixture-credential"
ENVIRON = {
    "ONEX_SETTINGS_STORE_KIND": "store_fake",
    "ONEX_SETTINGS_STORE_ADDRESS": "store-address",
    CREDENTIAL_INPUT: CREDENTIAL_VALUE,
}


class _Store:
    """A store holding one record, or raising what a lost connection raises."""

    def __init__(self) -> None:
        self.record: Mapping[str, Any] | None = None
        self.failure: Exception | None = None
        self.reads: list[str] = []

    async def read_current(self, overlay_id: str) -> Mapping[str, Any] | None:
        self.reads.append(overlay_id)
        await asyncio.sleep(0)
        if self.failure is not None:
            raise self.failure
        return self.record

    def holds(self, **entries: object) -> None:
        self.record = {
            "overlay_id": CONSUME_CONCURRENCY_OVERLAY_ID,
            "document": entries,
        }


class _Backend:
    """The shape a ``store_*`` plugin registers under ``onex.backends``."""

    spec = SimpleNamespace(
        kind="store_fake",
        inputs=("ONEX_SETTINGS_STORE_ADDRESS",),
        secrets=(CREDENTIAL_INPUT,),
    )

    def __init__(self, store: _Store) -> None:
        self.store = store
        self.builds: list[tuple[dict[str, str], dict[str, str]]] = []

    def build(self, inputs: Mapping[str, str], secrets: Mapping[str, str]) -> _Store:
        self.builds.append((dict(inputs), dict(secrets)))
        return self.store


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> _Backend:
    fake = _Backend(_Store())

    def _points(*, group: str, name: str) -> tuple[SimpleNamespace, ...]:
        assert group == "onex.backends"
        if name != "store_fake":
            return ()
        return (SimpleNamespace(load=lambda: lambda: fake),)

    monkeypatch.setattr(handler_consume_bound, "entry_points", _points)
    return fake


def _contract_file(tmp_path: Path, declaration: str = "") -> Path:
    path = tmp_path / "contract.yaml"
    path.write_text(
        f"""
name: {NODE}
node_type: EFFECT_GENERIC
contract_version: 1.0.0
description: fixture
event_bus:
  subscribe_topics:
    - {SUBSCRIBE_TOPIC}
  publish_topics:
    - {PUBLISH_TOPIC}
{declaration}""",
        encoding="utf-8",
    )
    return path


async def _bound(path: Path, environ: Mapping[str, str] = ENVIRON) -> int:
    """The bound the node handler answers for the contract."""
    result = await HandlerConsumeBound(environ=environ).handle(
        ModelConsumeBoundRequest(contract_key=NODE, contract_path=path)
    )
    return result.max_in_flight_records


@pytest.mark.asyncio
@pytest.mark.parametrize(("declaration", "expected"), [("", 1), (DECLARATION, 3)])
async def test_a_process_with_no_store_keeps_the_contract_bound(
    tmp_path: Path, backend: _Backend, declaration: str, expected: int
) -> None:
    assert await _bound(_contract_file(tmp_path, declaration), {}) == expected
    assert backend.builds == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("declaration", "expected"), [("", 1), (DECLARATION, 3)])
async def test_no_record_and_another_nodes_entry_keep_the_contract_bound(
    tmp_path: Path, backend: _Backend, declaration: str, expected: int
) -> None:
    path = _contract_file(tmp_path, declaration)
    assert await _bound(path) == expected
    backend.store.holds(node_other={"max_in_flight_records": 8})
    assert await _bound(path) == expected
    assert backend.store.reads == [CONSUME_CONCURRENCY_OVERLAY_ID] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("declaration", ["", DECLARATION])
async def test_the_stored_entry_is_the_bound(
    tmp_path: Path, backend: _Backend, declaration: str
) -> None:
    backend.store.holds(**{NODE: {"max_in_flight_records": 5}})

    assert await _bound(_contract_file(tmp_path, declaration)) == 5
    assert backend.builds == [
        (
            {"ONEX_SETTINGS_STORE_ADDRESS": "store-address"},
            {CREDENTIAL_INPUT: CREDENTIAL_VALUE},
        )
    ]


@pytest.mark.asyncio
async def test_concurrent_attaches_share_one_read_and_a_later_one_reads_again(
    tmp_path: Path, backend: _Backend
) -> None:
    path = _contract_file(tmp_path)
    backend.store.holds(**{NODE: {"max_in_flight_records": 2}})

    assert await asyncio.gather(*(_bound(path) for _ in range(20))) == [2] * 20
    assert len(backend.store.reads) == 1
    assert len(backend.builds) == 1

    backend.store.holds(**{NODE: {"max_in_flight_records": 6}})
    assert await _bound(path) == 6
    assert len(backend.builds) == 1


@pytest.mark.asyncio
async def test_an_unanswering_store_is_named_and_carries_no_backend_text(
    tmp_path: Path, backend: _Backend, caplog: pytest.LogCaptureFixture
) -> None:
    backend.store.failure = ConnectionError("could not log in with fixture-credential")

    assert await _bound(_contract_file(tmp_path, DECLARATION)) == 3

    assert "ConsumeConcurrencyStoreError" in caplog.text
    assert "ConnectionError" in caplog.text
    assert CREDENTIAL_VALUE not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["store_absent", "event_bus_kafka"])
async def test_a_kind_no_store_backend_registers_is_named(
    tmp_path: Path, backend: _Backend, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    environ = {**ENVIRON, "ONEX_SETTINGS_STORE_KIND": kind}

    assert await _bound(_contract_file(tmp_path), environ) == 1
    assert kind in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["ONEX_SETTINGS_STORE_ADDRESS", CREDENTIAL_INPUT])
async def test_a_missing_store_input_is_named(
    tmp_path: Path, backend: _Backend, caplog: pytest.LogCaptureFixture, missing: str
) -> None:
    environ = {name: value for name, value in ENVIRON.items() if name != missing}

    assert await _bound(_contract_file(tmp_path), environ) == 1
    assert missing in caplog.text
    assert backend.builds == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        {},
        {"document": "four"},
        {"document": {NODE: 4}},
        {"document": {NODE: {}}},
        {"document": {NODE: {"max_in_flight_records": 0}}},
        {"document": {NODE: {"max_in_flight_records": 65}}},
        {"document": {NODE: {"max_in_flight_records": 2, "extra": 1}}},
    ],
)
async def test_an_unusable_record_keeps_the_contract_bound(
    tmp_path: Path,
    backend: _Backend,
    caplog: pytest.LogCaptureFixture,
    record: Mapping[str, Any],
) -> None:
    backend.store.record = record

    assert await _bound(_contract_file(tmp_path, DECLARATION)) == 3
    assert "ConsumeConcurrencyStoreError" in caplog.text


class _RecordingBus(EventBusInmemory):
    """The real in-memory bus, recording what wiring asks of it."""

    def __init__(self) -> None:
        super().__init__(environment="test", group="omn25856-wiring")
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


async def _wire(tmp_path: Path, bus: _RecordingBus) -> object:
    """Wire through the real manifest path, not a hand-called internal."""
    contract = ModelDiscoveredContract(
        name=NODE,
        node_type="EFFECT_GENERIC",
        contract_version=ModelContractVersion(major=1, minor=0, patch=0),
        contract_path=_contract_file(tmp_path),
        entry_point_name=NODE,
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
    with patch(
        "omnibase_infra.runtime.auto_wiring.handler_wiring._import_handler_class",
        return_value=_Handler,
    ):
        return await wire_from_manifest(
            ModelAutoWiringManifest(contracts=(contract,)),
            MessageDispatchEngine(),
            event_bus=bus,
            environment="local",
        )


def _declare_store(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENVIRON.items():
        monkeypatch.setenv(name, value)


@pytest.mark.asyncio
async def test_wiring_declares_the_stored_bound_before_it_subscribes(
    tmp_path: Path, backend: _Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    _declare_store(monkeypatch)
    backend.store.holds(**{NODE: {"max_in_flight_records": 4}})
    bus = _RecordingBus()

    await _wire(tmp_path, bus)

    assert bus.calls == [
        ("declare", SUBSCRIBE_TOPIC, 4),
        ("subscribe", SUBSCRIBE_TOPIC, None),
    ]


@pytest.mark.asyncio
async def test_wiring_still_subscribes_on_an_unanswering_store(
    tmp_path: Path, backend: _Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    _declare_store(monkeypatch)
    backend.store.failure = ConnectionError("unreachable")
    bus = _RecordingBus()

    await _wire(tmp_path, bus)

    # One record at a time is the bus's own behaviour: nothing to declare.
    assert bus.calls == [("subscribe", SUBSCRIBE_TOPIC, None)]

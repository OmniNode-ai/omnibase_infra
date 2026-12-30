# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The planted faults of the consumer attach verdict loader (OMN-28648)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

import omnibase_infra.services.service_runtime_health_monitor as mon
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.handlers.boot_demand_split import split_boot_set_by_demand
from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers.handler_consumer_attach_verdict import (
    HandlerConsumerAttachVerdictCompute,
)
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
    contract_subscribes_a_command_topic,
)
from tests.helpers.consumer_attach_callers import _contract

pytestmark = pytest.mark.unit

_REAL_HANDLER_MODULE = (
    "omnibase_infra.nodes.node_consumer_attach_verdict_compute.handlers"
    ".handler_consumer_attach_verdict"
)
_REAL_HANDLER_NAME = "HandlerConsumerAttachVerdictCompute"
_CONTRACT_RELATIVE = (
    Path("nodes") / "node_consumer_attach_verdict_compute" / "contract.yaml"
)
_REAL_CONTRACT = Path(mon.__file__).resolve().parents[1] / _CONTRACT_RELATIVE


def _topic(name: str) -> str:
    """A command topic, joined here so no topic literal stands in the file."""
    return ".".join(("onex", "cmd", "test", name, "v1"))


class HandlerReturnsNone:
    """Existing handler class whose trial result is not a verdict result."""

    def handle(self, request: ModelConsumerAttachVerdictComputeRequest) -> None:
        """Return no verdict result."""
        return


class HandlerNoHandle:
    """Constructible class with no handle method."""


def factory_consumer_attach_verdict() -> HandlerConsumerAttachVerdictCompute:
    """Factory function returning a real handler instance."""
    return HandlerConsumerAttachVerdictCompute()


class HandlerAsyncHandle:
    """Handler whose handle is a coroutine function."""

    async def handle(self, request: ModelConsumerAttachVerdictComputeRequest) -> Any:
        """Return a verdict result asynchronously."""
        return HandlerConsumerAttachVerdictCompute().handle(request)


class HandlerTwoRequiredArgs:
    """Handler whose handle requires two arguments."""

    def handle(
        self,
        request: ModelConsumerAttachVerdictComputeRequest,
        extra: Any,
    ) -> Any:
        """Return a verdict result when called with two arguments."""
        return HandlerConsumerAttachVerdictCompute().handle(request)


class HandlerGeneratorHandle:
    """Handler whose handle is a generator function."""

    def handle(
        self, request: ModelConsumerAttachVerdictComputeRequest
    ) -> Iterator[Any]:
        """Yield a verdict result."""
        yield HandlerConsumerAttachVerdictCompute().handle(request)


class HandlerAsyncGeneratorHandle:
    """Handler whose handle is an async generator function."""

    async def handle(self, request: ModelConsumerAttachVerdictComputeRequest) -> Any:
        """Yield a verdict result asynchronously."""
        yield HandlerConsumerAttachVerdictCompute().handle(request)


class HandlerKeywordOnlyHandle:
    """Handler whose handle takes the request only by keyword."""

    def handle(self, *, request: ModelConsumerAttachVerdictComputeRequest) -> Any:
        """Return a verdict result for a keyword-only request."""
        return HandlerConsumerAttachVerdictCompute().handle(request)


def _real_contract_data() -> dict[str, Any]:
    """Return the real contract parsed as a mapping."""
    loaded = yaml.safe_load(_REAL_CONTRACT.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _real_handler_entry() -> dict[str, Any]:
    """Return a copy of the real handler entry."""
    data = _real_contract_data()
    handlers = data["handler_routing"]["handlers"]
    assert isinstance(handlers, list) and handlers
    entry = handlers[0]
    assert isinstance(entry, dict)
    return entry


def _handler_entry_for(
    handler_name: str, handler_module: str = __name__
) -> dict[str, Any]:
    """Return the real handler entry pointing at the named handler."""
    entry = _real_handler_entry()
    handler = entry["handler"]
    assert isinstance(handler, dict)
    handler["name"] = handler_name
    handler["module"] = handler_module
    return entry


def _write_contract(contract_path: Path, handlers: Any) -> None:
    """Write a contract whose only change is its handler_routing.handlers."""
    data = _real_contract_data()
    routing = data["handler_routing"]
    assert isinstance(routing, dict)
    routing["handlers"] = handlers
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture(autouse=True)
def _clear_verdict_cache() -> Iterator[None]:
    """Clear the cached verdict before and after every test."""
    mon.load_consumer_attach_verdict.cache_clear()
    yield
    mon.load_consumer_attach_verdict.cache_clear()


@pytest.fixture
def contract_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the loader at a writable contract under tmp_path."""
    path = tmp_path / _CONTRACT_RELATIVE
    _write_contract(path, [_real_handler_entry()])
    monkeypatch.setattr(
        mon,
        "__file__",
        str(tmp_path / "services" / "service_runtime_health_monitor.py"),
    )
    return path


def _bad_handlers() -> list[tuple[str, Any]]:
    """Return the parametrized invalid handler_routing.handlers values."""
    real_entry = _real_handler_entry()
    return [
        (
            "different_existing_class_returns_none",
            [_handler_entry_for("HandlerReturnsNone")],
        ),
        ("real_handler_twice", [real_entry, _real_handler_entry()]),
        ("handlers_none_entry", [None]),
        (
            "handler_none",
            [{**real_entry, "handler": None}],
        ),
        ("no_handle_method", [_handler_entry_for("HandlerNoHandle")]),
        (
            "factory_function",
            [_handler_entry_for("factory_consumer_attach_verdict")],
        ),
        ("async_handle", [_handler_entry_for("HandlerAsyncHandle")]),
        (
            "two_required_arguments",
            [_handler_entry_for("HandlerTwoRequiredArgs")],
        ),
        ("generator_handle", [_handler_entry_for("HandlerGeneratorHandle")]),
        (
            "async_generator_handle",
            [_handler_entry_for("HandlerAsyncGeneratorHandle")],
        ),
        (
            "keyword_only_handle",
            [_handler_entry_for("HandlerKeywordOnlyHandle")],
        ),
    ]


@pytest.mark.parametrize(
    ("case_name", "handlers"),
    _bad_handlers(),
    ids=[case for case, _ in _bad_handlers()],
)
def test_invalid_contract_raises_and_is_not_cached(
    case_name: str, handlers: Any, contract_path: Path
) -> None:
    """Each invalid contract raises with its path and leaves the cache empty."""
    _write_contract(contract_path, handlers)
    with pytest.raises(ProtocolConfigurationError) as excinfo:
        mon.load_consumer_attach_verdict()
    assert str(contract_path) in str(excinfo.value)
    assert mon.load_consumer_attach_verdict.cache_info().currsize == 0


def test_good_contract_loads_real_handler(contract_path: Path) -> None:
    """The unmodified contract loads a real verdict handler."""
    verdict = mon.load_consumer_attach_verdict()
    assert isinstance(verdict, HandlerConsumerAttachVerdictCompute)
    assert mon.load_consumer_attach_verdict.cache_info().currsize == 1


def test_retry_after_unreadable_and_invalid_utf8_contract(
    contract_path: Path,
) -> None:
    """Failures are not cached, so a later good contract loads in-process."""
    contract_path.chmod(0)
    try:
        with pytest.raises(PermissionError):
            contract_path.read_bytes()
        with pytest.raises(ProtocolConfigurationError) as excinfo:
            mon.load_consumer_attach_verdict()
    finally:
        contract_path.chmod(0o600)
    assert str(contract_path) in str(excinfo.value)

    contract_path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ProtocolConfigurationError) as excinfo:
        mon.load_consumer_attach_verdict()
    assert str(contract_path) in str(excinfo.value)

    _write_contract(contract_path, [_real_handler_entry()])
    verdict = mon.load_consumer_attach_verdict()
    assert isinstance(verdict, HandlerConsumerAttachVerdictCompute)


def _request_for(
    fact: ModelAttachContractFacts,
) -> ModelConsumerAttachVerdictComputeRequest:
    """Build a verdict request for one contract fact."""
    return ModelConsumerAttachVerdictComputeRequest(contracts=(fact,))


def test_loaded_instance_holds_no_state(contract_path: Path) -> None:
    """Interleaved requests on one instance match fresh instances."""
    verdict = mon.load_consumer_attach_verdict()
    fact_a = ModelAttachContractFacts(
        name="node_a",
        subscribe_topics=(_topic("a"),),
        plugin_managed=False,
        has_handler_routing=True,
    )
    fact_b = ModelAttachContractFacts(
        name="node_b",
        subscribe_topics=(_topic("b"),),
        plugin_managed=True,
        has_handler_routing=False,
    )
    request_a = _request_for(fact_a)
    request_b = _request_for(fact_b)

    first_a = verdict.handle(request_a)
    first_b = verdict.handle(request_b)
    second_a = verdict.handle(request_a)
    second_b = verdict.handle(request_b)

    fresh = HandlerConsumerAttachVerdictCompute()
    assert first_a == fresh.handle(request_a)
    assert first_b == fresh.handle(request_b)
    assert second_a == first_a
    assert second_b == first_b


async def _split_by_demand(count: int) -> None:
    """Run the real boot demand split over ``count`` contracts, none in use."""
    contracts = tuple(
        _contract(f"node_{index}", (_topic(f"split_{index}"),))
        for index in range(count)
    )

    async def watch(
        topics: object, on_first_record: object, **watched: object
    ) -> tuple[frozenset[str], AsyncMock]:
        return frozenset(), AsyncMock()

    await split_boot_set_by_demand(
        [(MagicMock(), contract) for contract in contracts],
        watch_idle_topics=watch,
        start=AsyncMock(),
        exclude=MagicMock(),
        watch_stops_out=None,
        defer_retained=True,
    )


@pytest.mark.asyncio
async def test_a_demand_split_over_many_contracts_loads_once(
    contract_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contract file is read once however many contracts are asked about."""
    counter = MagicMock(wraps=mon.load_handler_class_info_from_contract)
    monkeypatch.setattr(mon, "load_handler_class_info_from_contract", counter)

    await _split_by_demand(25)

    assert counter.call_count == 1


@pytest.mark.asyncio
async def test_a_verdict_that_raises_reaches_the_demand_split(
    contract_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split gets the error; it is not turned into "required"."""
    mon.load_consumer_attach_verdict()
    monkeypatch.setattr(
        HandlerConsumerAttachVerdictCompute,
        "handle",
        MagicMock(side_effect=RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        await _split_by_demand(1)


def test_verdict_runtime_error_is_not_swallowed(
    contract_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A RuntimeError from handle propagates and fails the readiness probe."""
    verdict = mon.load_consumer_attach_verdict()

    def boom(
        self: HandlerConsumerAttachVerdictCompute,
        request: ModelConsumerAttachVerdictComputeRequest,
    ) -> Any:
        """Raise the expected runtime error."""
        raise RuntimeError("boom")

    monkeypatch.setattr(HandlerConsumerAttachVerdictCompute, "handle", boom)

    contract = _contract("node_boom", (_topic("test"),))
    with pytest.raises(RuntimeError, match="boom"):
        contract_subscribes_a_command_topic(contract)

    ready, detail = ContractAttachReadinessGate((), attach_verdict=verdict).probe()
    assert ready is False
    assert detail["summary"] == (
        "0/0 contracts attached, consumer attach verdict failed: "
        "RuntimeError: boom; roster not judged"
    )

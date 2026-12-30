# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The readiness gate takes its status from the node (OMN-28648 AC2).

Driven through ``status()``, ``probe()``, the kernel's boot reader and ``/ready``
over HTTP on a real runtime process.
"""

from __future__ import annotations

import inspect
import logging
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import pytest

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.handlers.boot_readiness_checks import record_attach_gate
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)

format_attach_summary = ModelContractAttachGateStatus.summary_line
from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.runtime.health import contract_attach_readiness_gate as gate_module
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)
from omnibase_infra.services.health_checker import ServiceHealth
from tests.helpers.consumer_attach_callers import FailingVerdict

pytestmark = pytest.mark.unit

_CMD = ".".join(("onex", "cmd", "demo", "do-work", "v1"))
_EVT = ".".join(("onex", "evt", "demo", "done", "v1"))
_BODY_KEYS = {
    "phase",
    "required_contracts",
    "attached_contracts",
    "not_ready_contracts",
    "failed_contracts",
    "pending_contracts",
    "excluded_contracts",
    "summary",
}


def _facts(name: str, topic: str = _CMD, **fields: Any) -> ModelAttachContractFacts:
    return ModelAttachContractFacts(name=name, subscribe_topics=(topic,), **fields)


_CONTRACTS = (
    _facts("a"),
    _facts("b"),
    _facts("c"),
    _facts("p", plugin_managed=True),
    _facts("u", has_handler_routing=False),
    _facts("e", _EVT),
)


def _result(name: str, status: EnumContractAttachStatus) -> ModelContractAttachResult:
    return ModelContractAttachResult(contract_name=name, status=status)


def _attached(*names: str) -> tuple[ModelContractAttachResult, ...]:
    return tuple(_result(n, EnumContractAttachStatus.ATTACHED) for n in names)


def _excluded(name: str) -> tuple[ModelContractAttachExclusion, ...]:
    return (
        ModelContractAttachExclusion(
            contract_name=name,
            reason=EnumContractAttachExclusionReason.NOT_WIRED,
        ),
    )


def _gate(verdict: Any = None, contracts: Any = _CONTRACTS) -> Any:
    build: Any = gate_module.ContractAttachReadinessGate
    return build(contracts, attach_verdict=verdict or FailingVerdict())


def test_nothing_attempted_is_pending_not_ready() -> None:
    status = _gate().status()
    assert isinstance(status, ModelContractAttachGateStatus)
    assert status.phase.value == "wiring_in_progress"
    assert not status.ready
    assert status.required_contracts == ("a", "b", "c")
    assert status.pending_contracts == ("a", "b", "c")


def test_the_original_roster_is_named_before_any_attempt() -> None:
    assert _gate().required_contract_names == frozenset({"a", "b", "c"})


def test_the_gate_asks_the_node() -> None:
    verdict = FailingVerdict()
    gate = _gate(verdict)
    gate.status()
    assert verdict.calls >= 1


def test_the_gate_derives_no_required_set_of_its_own() -> None:
    # The name stays while a test of omnimarket imports it (OMN-28648). It hands
    # the manifest to the node and reads no field of a contract itself.
    name_kept = inspect.getsource(gate_module.derive_required_contract_names)
    body = name_kept.split('"""')[-1]
    assert "required_contract_names" in body
    for word in ("plugin_managed", "handler_routing", "command_topic", "topics"):
        assert word not in body
    assert not inspect.iscoroutinefunction(
        gate_module.ContractAttachReadinessGate.status
    )


def test_a_late_attach_flips_and_a_regression_flips_back() -> None:
    gate = _gate()
    gate.record(_attached("a", "c"))
    gate.record((_result("b", EnumContractAttachStatus.NOT_READY),))
    assert gate.status().phase.value == "blocked"
    assert gate.status().not_ready_contracts == ("b",)
    gate.record(_attached("b"))
    assert gate.status().ready
    assert gate.status().attached_contracts == ("a", "b", "c")
    gate.record((_result("a", EnumContractAttachStatus.FAILED),))
    status = gate.status()
    assert not status.ready
    assert status.failed_contracts == ("a",)


def test_an_exclusion_never_covers_a_failed_attempt() -> None:
    gate = _gate()
    gate.exclude(_excluded("c"))
    gate.record((*_attached("a", "b"), _result("c", EnumContractAttachStatus.FAILED)))
    status = gate.status()
    assert not status.ready
    assert status.failed_contracts == ("c",)
    assert status.excluded_contracts == ()


def test_an_excluded_contract_leaves_the_required_list_only() -> None:
    gate = _gate()
    gate.exclude(_excluded("b"))
    gate.record(_attached("a", "c"))
    status = gate.status()
    assert status.ready
    assert status.required_contracts == ("a", "c")
    assert [e.contract_name for e in status.excluded_contracts] == ["b"]
    assert gate.required_contract_names == frozenset({"a", "b", "c"})


def test_a_good_answer_has_no_failure_key() -> None:
    gate = _gate()
    gate.record(_attached("a", "b", "c"))
    ready, detail = gate.probe()
    assert ready
    assert set(detail) - {"lazy_start"} == _BODY_KEYS


def test_a_first_failure_says_the_roster_was_not_judged() -> None:
    verdict = FailingVerdict()
    verdict.failing = RuntimeError("gate-text-501")
    gate = _gate(verdict)

    status = gate.status()

    assert status.phase.value == "blocked"
    assert not status.ready
    assert "RuntimeError" in status.failure
    assert "gate-text-501" in status.failure
    assert "roster not judged" in status.failure
    assert status.required_contracts == ()
    assert status.attached_contracts == ()
    assert "gate-text-501" in format_attach_summary(status)


def test_a_first_failure_does_not_raise_through_the_boot_reader(
    caplog: pytest.LogCaptureFixture,
) -> None:
    verdict = FailingVerdict()
    verdict.failing = RuntimeError("gate-text-502")
    gate = _gate(verdict)
    with caplog.at_level(logging.INFO):
        assert gate.required_contract_names is not None
        record_attach_gate(gate, _attached("a"), (), "check")
    assert any("gate-text-502" in record.getMessage() for record in caplog.records), (
        "boot log does not carry the failure"
    )


def test_a_failure_after_a_good_answer_never_shows_two_equal_lists() -> None:
    verdict = FailingVerdict()
    gate = _gate(verdict)
    gate.exclude(_excluded("b"))
    gate.record(_attached("a", "c"))
    good = gate.status()
    assert good.required_contracts == good.attached_contracts == ("a", "c")

    verdict.failing = RuntimeError("gate-text-503")
    broken = gate.status()
    assert not broken.ready
    assert broken.phase.value == "blocked"
    assert broken.attached_contracts == ()
    assert broken.required_contracts == ("a", "b", "c")
    assert gate.required_contract_names == frozenset({"a", "b", "c"})

    verdict.failing = None
    assert gate.status() == good
    ready, detail = gate.probe()
    assert ready
    assert "failure" not in detail


@asynccontextmanager
async def _served(gate: Any) -> AsyncIterator[str]:
    """A real ServiceHealth whose runtime is ready but for the gate's probe."""

    class _Runtime:
        is_running = True

        async def readiness_check(
            self, correlation_id: object = None
        ) -> dict[str, object]:
            ready, detail = gate.probe()
            return {
                "ready": ready,
                "is_running": True,
                "is_draining": False,
                "event_bus_readiness": {},
                "supplemental_readiness": {
                    "contract_attach": {"ready": ready, **detail}
                },
            }

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    build: Any = ServiceHealth
    server = build(runtime=_Runtime(), port=port, host="127.0.0.1")
    await server.start()
    try:
        yield f"http://127.0.0.1:{port}/ready"
    finally:
        await server.stop()


async def _ready(url: str) -> tuple[int, dict[str, Any]]:
    async with aiohttp.ClientSession() as session, session.get(url) as response:
        body = await response.json()
        return response.status, _block(body)


def _block(body: Any) -> dict[str, Any]:
    """The contract_attach block wherever the body nests it."""
    if isinstance(body, dict):
        if "contract_attach" in body:
            return dict(body["contract_attach"])
        for value in body.values():
            found = _block(value)
            if found:
                return found
    return {}


@pytest.mark.asyncio
async def test_ready_over_http_through_every_state() -> None:
    verdict = FailingVerdict()
    gate = _gate(verdict)
    async with _served(gate) as url:
        code, block = await _ready(url)
        assert (code, block["pending_contracts"]) == (503, ["a", "b", "c"])

        gate.record((*_attached("a"), _result("b", EnumContractAttachStatus.NOT_READY)))
        gate.exclude(_excluded("c"))
        code, block = await _ready(url)
        assert (code, block["phase"]) == (503, "blocked")
        assert block["not_ready_contracts"] == ["b"]
        assert [e["contract_name"] for e in block["excluded_contracts"]] == ["c"]

        gate.record(_attached("b"))
        code, block = await _ready(url)
        assert code == 200
        assert set(block) - {"lazy_start"} == _BODY_KEYS | {"ready"}

        verdict.failing = RuntimeError("gate-text-504")
        code, block = await _ready(url)
        assert code == 503
        assert "gate-text-504" in block["failure"]
        assert "gate-text-504" in block["summary"]
        assert block["attached_contracts"] == []

        verdict.failing = None
        code, block = await _ready(url)
        assert code == 200
        assert "failure" not in block

        gate.record((_result("a", EnumContractAttachStatus.FAILED),))
        code, block = await _ready(url)
        assert (code, block["failed_contracts"]) == (503, ["a"])


def test_a_node_that_raises_on_the_first_call_never_gives_an_empty_roster() -> None:
    verdict = FailingVerdict()
    verdict.failing = RuntimeError("node broke")
    gate = _gate(verdict)
    assert gate.required_contract_names == frozenset({"a", "b", "c", "p", "u", "e"})
    status = gate.status()
    assert not status.ready
    assert "roster not judged" in (status.failure or "")

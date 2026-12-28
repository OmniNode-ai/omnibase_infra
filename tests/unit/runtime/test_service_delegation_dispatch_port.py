# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import asyncio
import json
import sys
import types
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

import omnibase_infra.runtime.dogfood_delegation_fault_routes as fault_routes
from omnibase_core.models.delegation.wire import ModelDelegationRequest
from omnibase_core.models.dispatch.model_dispatch_bus_command import (
    ModelDispatchBusCommand,
)
from omnibase_core.models.dispatch.model_dispatch_bus_terminal_result import (
    ModelDispatchBusTerminalResult,
)
from omnibase_infra.errors import InfraUnavailableError
from omnibase_infra.event_bus.event_bus_inmemory import EventBusInmemory
from omnibase_infra.event_bus.models.model_event_message import ModelEventMessage
from omnibase_infra.handlers.handler_delegation_dispatch_port import (
    RuntimeDelegationDispatchPort,
    _select_delegation_route,
)
from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    HandlerDelegationDispatchTerminal,
    _normalize_result_payload,
)
from omnibase_infra.runtime.runtime_local_ingress import ModelRuntimeLocalIngressRoute
from omnibase_infra.runtime.service_pattern_b_broker import TerminalPayload
from tests.helpers.cli_registry_stand_in import (
    install_stand_in_registry,
    wiring_authority,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _declared_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatch with no budget arguments resolves the class's declared budget (OMN-21604)."""
    install_stand_in_registry(monkeypatch, wiring_authority())


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_normalization_does_not_invent_timeout_for_other_statuses(status: str) -> None:
    result = _normalize_result_payload(status=status, payload={}, error_message=None)
    assert "terminal_failure_cause" not in result


def test_timeout_normalization_preserves_the_recorded_terminal_cause() -> None:
    result = _normalize_result_payload(
        status="timeout",
        payload={"terminal_failure_cause": "quality_gate_refused"},
        error_message=None,
    )
    assert result["terminal_failure_cause"] == "quality_gate_refused"


@pytest.mark.parametrize("payload", [{}, {"terminal_failure_cause": None}])
def test_timeout_without_recorded_cause_is_typed(payload: dict[str, object]) -> None:
    result = _normalize_result_payload(
        status="timeout", payload=payload, error_message=None
    )
    assert result["terminal_failure_cause"] == "timeout"


def _route(
    *,
    package_name: str,
    terminal_events: tuple[str, ...],
    command_topic: str | None = None,
    contract_name: str = "node_delegation_orchestrator",
    contract_path: str | None = None,
) -> ModelRuntimeLocalIngressRoute:
    return ModelRuntimeLocalIngressRoute(
        node_name=contract_name,
        contract_name=contract_name,
        command_topic=(
            command_topic
            if command_topic is not None
            else f"onex.cmd.{package_name}.delegation-request.v1"
        ),
        event_type=f"{package_name}.delegation-request",
        terminal_event=terminal_events[0] if terminal_events else None,
        terminal_events=terminal_events,
        contract_path=(
            contract_path
            if contract_path is not None
            else f"/contracts/{package_name}/node_delegation_orchestrator.yaml"
        ),
        package_name=package_name,
    )


def test_select_delegation_route_binds_omnimarket_only() -> None:
    """Resolution binds the omnimarket route and ignores the infra surface.

    OMN-13547: the empty infra shell was deleted; resolution must bind
    omnimarket regardless of whether a (now-impossible) infra route would
    otherwise satisfy the terminal interface.
    """
    routes = {
        "omnimarket.node_delegation_orchestrator.delegation.orchestrate": _route(
            package_name="omnimarket",
            terminal_events=(
                "onex.evt.omnimarket.delegation-completed.v1",
                "onex.evt.omnimarket.delegation-failed.v1",
            ),
        ),
        "omnibase_infra.node_delegation_orchestrator.delegation.orchestrate": _route(
            package_name="omnibase_infra",
            terminal_events=(
                "onex.evt.omnibase-infra.delegation-completed.v1",
                "onex.evt.omnibase-infra.delegation-failed.v1",
            ),
        ),
    }

    selected = _select_delegation_route(routes)

    assert (
        selected.alias
        == "omnimarket.node_delegation_orchestrator.delegation.orchestrate"
    )
    assert selected.route.package_name == "omnimarket"


def test_select_delegation_route_fails_closed_when_only_infra_route_present() -> None:
    """No omnimarket engine -> fail closed; never resolve a non-omnimarket route.

    OMN-13547: there is no infra-local fallback. A residual infra-shaped route
    must NOT be selected; the resolver raises a typed InfraUnavailableError.
    """
    routes = {
        "omnibase_infra.node_delegation_orchestrator.delegation.orchestrate": _route(
            package_name="omnibase_infra",
            terminal_events=(
                "onex.evt.omnibase-infra.delegation-completed.v1",
                "onex.evt.omnibase-infra.delegation-failed.v1",
            ),
        ),
    }

    with pytest.raises(InfraUnavailableError, match="No omnimarket delegation engine"):
        _select_delegation_route(routes)


def test_select_delegation_route_fails_closed_when_no_route_present() -> None:
    """Empty route map -> fail closed (omnimarket package absent)."""
    with pytest.raises(InfraUnavailableError, match="No omnimarket delegation engine"):
        _select_delegation_route({})


def test_select_delegation_route_resolves_single_omnimarket_route() -> None:
    routes = {
        "omnimarket.node_delegation_orchestrator.delegation.orchestrate": _route(
            package_name="omnimarket",
            terminal_events=(
                "onex.evt.omnimarket.delegation-completed.v1",
                "onex.evt.omnimarket.delegation-failed.v1",
            ),
        ),
    }

    selected = _select_delegation_route(routes)

    assert (
        selected.alias
        == "omnimarket.node_delegation_orchestrator.delegation.orchestrate"
    )


def test_select_delegation_route_rejects_invalid_omnimarket_route() -> None:
    """An omnimarket route without a success+failure terminal interface fails closed."""
    routes = {
        "delegation.orchestrate": _route(
            package_name="omnimarket",
            terminal_events=(),
            command_topic="onex.cmd.omnimarket.delegation-request.v1",
        ),
    }

    with pytest.raises(InfraUnavailableError, match="No omnimarket delegation engine"):
        _select_delegation_route(routes)


def test_select_delegation_route_accepts_valid_public_omnimarket_fallback() -> None:
    """The bare 'delegation.orchestrate' alias resolves only for omnimarket."""
    route = _route(
        package_name="omnimarket",
        terminal_events=(
            "onex.evt.omnimarket.delegation-completed.v1",
            "onex.evt.omnimarket.delegation-failed.v1",
        ),
    )

    selected = _select_delegation_route({"delegation.orchestrate": route})

    assert selected.alias == "delegation.orchestrate"
    assert selected.route is route


def test_select_delegation_route_rejects_bare_alias_for_non_omnimarket() -> None:
    """The bare alias must NOT resolve a non-omnimarket (e.g. infra) route."""
    route = _route(
        package_name="omnibase_infra",
        terminal_events=(
            "onex.evt.omnibase-infra.delegation-completed.v1",
            "onex.evt.omnibase-infra.delegation-failed.v1",
        ),
    )

    with pytest.raises(InfraUnavailableError, match="No omnimarket delegation engine"):
        _select_delegation_route({"delegation.orchestrate": route})


def test_select_delegation_route_ambiguous_omnimarket_routes_fail_closed() -> None:
    """Two distinct omnimarket routes with the interface -> ambiguous, fail closed."""
    routes = {
        "delegation.orchestrate": _route(
            package_name="omnimarket",
            terminal_events=(
                "onex.evt.omnimarket.delegation-completed.v1",
                "onex.evt.omnimarket.delegation-failed.v1",
            ),
            command_topic="onex.cmd.omnimarket.delegation-request.v1",
            contract_path="/contracts/omnimarket/node_delegation_orchestrator.yaml",
        ),
        "omnimarket.node_delegation_orchestrator.delegation.orchestrate": _route(
            package_name="omnimarket",
            terminal_events=(
                "onex.evt.omnimarket.delegation-completed-alt.v1",
                "onex.evt.omnimarket.delegation-failed-alt.v1",
            ),
            command_topic="onex.cmd.omnimarket.delegation-request-alt.v1",
            contract_path="/contracts/omnimarket/node_delegation_orchestrator_alt.yaml",
        ),
    }

    with pytest.raises(InfraUnavailableError, match="Ambiguous delegation dispatch"):
        _select_delegation_route(routes)


async def _dispatch_with_fake_broker(
    monkeypatch: pytest.MonkeyPatch,
    **dispatch_kwargs: object,
) -> tuple[
    ModelRuntimeLocalIngressRoute,
    list[dict[str, object]],
    list[float],
    list[dict[str, object]],
]:
    route = _route(
        package_name="omnimarket",
        terminal_events=(
            "onex.evt.omnibase-infra.delegation-completed.v1",
            "onex.evt.omnibase-infra.delegation-failed.v1",
        ),
    )
    captured_timeout_seconds: list[float] = []
    captured_payloads: list[dict[str, object]] = []
    captured_broker_kwargs: list[dict[str, object]] = []

    class FakeRuntimeBus:
        environment = "test"
        bootstrap_servers = "localhost:9092"

    class FakeBroker:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.args = _args
            self.kwargs = _kwargs
            captured_broker_kwargs.append(dict(_kwargs))

        async def dispatch_request(
            self, command: ModelDispatchBusCommand
        ) -> tuple[object, object]:
            await asyncio.sleep(0)
            captured_timeout_seconds.append(command.timeout_seconds)
            captured_payloads.append(dict(command.payload))
            return route, ModelDispatchBusTerminalResult(
                correlation_id=uuid4(),
                status="completed",
                payload={"content": "ok"},
                completed_at=datetime.now(UTC),
            )

    monkeypatch.setattr(
        "omnibase_infra.handlers.handler_delegation_dispatch_port.RuntimePatternBBroker",
        FakeBroker,
    )
    # Route admission is exercised by the bounded-route suite. These generic
    # payload tests use an intentionally non-bounded lane so they can assert
    # dispatch serialization without depending on a neighboring Market checkout.
    monkeypatch.setattr(
        "omnibase_infra.handlers.handler_delegation_dispatch_port.resolve_bounded_delegation_route",
        lambda **_kwargs: None,
    )
    port = RuntimeDelegationDispatchPort(
        event_bus=FakeRuntimeBus(),  # type: ignore[arg-type]
        routes={
            "omnimarket.node_delegation_orchestrator.delegation.orchestrate": route
        },
        terminal=HandlerDelegationDispatchTerminal(),
    )

    dispatch_args = {
        "prompt": "probe",
        "task_type": "document",
        "correlation_id": uuid4(),
        "max_tokens": 512,
        "source_file_path": None,
        "source_session_id": None,
        "wait": True,
        "execution_timeout_seconds": 240,
        "terminal_delivery_margin_seconds": 60,
        "output_schema_key": None,
    } | dispatch_kwargs
    await port.dispatch(
        **dispatch_args,  # type: ignore[arg-type]
    )
    return route, captured_payloads, captured_timeout_seconds, captured_broker_kwargs


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_respects_dispatch_timeout_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route, payloads, timeout_seconds, broker_kwargs = await _dispatch_with_fake_broker(
        monkeypatch
    )

    assert timeout_seconds == [300.0]
    assert payloads[0]["prompt"] == "probe"
    assert payloads[0]["task_type"] == "document"
    assert payloads[0]["requested_timeout_seconds"] == 240
    assert "terminal_delivery_margin_seconds" not in payloads[0]
    assert "no_escalation" not in payloads[0]
    assert ModelDelegationRequest.model_validate(payloads[0]).no_escalation is False
    assert broker_kwargs[0]["command_topic"] == route.command_topic


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_carries_trace_id_onto_the_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace_id = uuid4()
    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch, trace_id=trace_id, queue_wait_ms=42
    )

    assert payloads[0]["trace_id"] == str(trace_id)
    assert "queue_wait_ms" not in payloads[0]
    assert ModelDelegationRequest.model_validate(payloads[0]).trace_id == trace_id


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_omits_absent_trace_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, payloads, _, _ = await _dispatch_with_fake_broker(monkeypatch)

    assert "trace_id" not in payloads[0]


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_forwards_quality_contract_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The port must accept and forward quality_contract_mode and acceptance_criteria."""
    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch,
        quality_contract_mode="replace_task_class",
        acceptance_criteria=("response_non_empty", "plain_text_only"),
    )

    assert payloads[0]["quality_contract_mode"] == "replace_task_class"
    assert payloads[0]["acceptance_criteria"] == [
        "response_non_empty",
        "plain_text_only",
    ]


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_defaults_quality_contract_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When kwargs omitted, payload carries wire-model defaults."""
    _, payloads, _, _ = await _dispatch_with_fake_broker(monkeypatch)

    assert payloads[0]["quality_contract_mode"] == "extend_task_class"
    assert payloads[0]["acceptance_criteria"] == []


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_accepts_absent_optional_bus_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handler compatibility kwargs must not break the existing bus route."""
    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch,
        backend_id=None,
        response_contract=None,
        system_prompt=None,
        temperature=None,
        response_format=None,
    )

    assert "backend_id" not in payloads[0]
    assert "response_contract" not in payloads[0]
    assert "system_prompt" not in payloads[0]
    assert "temperature" not in payloads[0]
    assert "response_format" not in payloads[0]


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_forwards_declared_fault_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validated isolated pin is carried unchanged onto the public bus wire."""
    monkeypatch.setattr(
        fault_routes,
        "load_dogfood_delegation_fault_routes",
        lambda **_kwargs: (SimpleNamespace(backend_key="dogfood-fault-429"),),
    )
    monkeypatch.setattr(
        fault_routes,
        "resolve_dogfood_delegation_fault_route",
        lambda **_kwargs: SimpleNamespace(
            no_escalation=True,
            requested_timeout_seconds=240,
        ),
    )

    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch,
        backend_id="dogfood-fault-429",
        no_escalation=True,
    )

    assert payloads[0]["backend_id"] == "dogfood-fault-429"
    assert payloads[0]["no_escalation"] is True
    assert payloads[0]["requested_timeout_seconds"] == 240
    assert ModelDelegationRequest.model_validate(payloads[0]).no_escalation is True


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_rejects_unpinned_no_escalation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fault-only retry policy cannot be requested without its route pin."""
    with pytest.raises(ValueError, match="requires backend_id"):
        await _dispatch_with_fake_broker(monkeypatch, no_escalation=True)


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_forwards_response_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deployed-lane command carries the schema the model must be shown."""
    response_contract = {
        "type": "object",
        "properties": {"category": {"type": "string"}},
        "required": ["category"],
    }

    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch, response_contract=response_contract
    )

    assert payloads[0]["response_contract"] == response_contract


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_publishes_completion_shaping_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-15482: the three wire fields ride the bus command and validate there."""
    _, payloads, _, _ = await _dispatch_with_fake_broker(
        monkeypatch,
        system_prompt="Answer tersely.",
        temperature=0.2,
        response_format={"type": "json_object"},
    )

    assert payloads[0]["system_prompt"] == "Answer tersely."
    assert payloads[0]["temperature"] == 0.2
    assert payloads[0]["response_format"] == {"type": "json_object"}
    # The consumer validates the command payload as the canonical wire request,
    # which forbids extras: what is published must parse there.
    wire = ModelDelegationRequest.model_validate(payloads[0])
    assert wire.system_prompt == "Answer tersely."
    assert wire.temperature == 0.2
    assert wire.response_format == {"type": "json_object"}


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_publishes_zero_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A temperature of 0.0 is a value, not an absent field."""
    _, payloads, _, _ = await _dispatch_with_fake_broker(monkeypatch, temperature=0.0)

    assert payloads[0]["temperature"] == 0.0


_REFUSAL_MODULE = (
    "omnimarket.nodes.node_delegate_skill_orchestrator.ports."
    "port_runtime_delegation_dispatch"
)


class _StubRefusedError(ValueError):
    refusal_code = "dispatch_option_unsupported"


def _install_refusal_class(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the consumer's refusal class; it is not installed here."""
    module = types.ModuleType(_REFUSAL_MODULE)
    module.__dict__["DispatchOptionRefusedError"] = _StubRefusedError
    monkeypatch.setitem(sys.modules, _REFUSAL_MODULE, module)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dispatch_kwargs", "unsupported_feature"),
    [
        ({"model": "google/gemini-2.5-flash-lite"}, "model"),
        ({"probe_ladder": object()}, "probe_ladder"),
    ],
)
async def test_runtime_delegation_dispatch_port_rejects_unsupported_bus_features(
    monkeypatch: pytest.MonkeyPatch,
    dispatch_kwargs: dict[str, object],
    unsupported_feature: str,
) -> None:
    """The two features the bus wire cannot carry still fail closed."""
    _install_refusal_class(monkeypatch)
    with pytest.raises(_StubRefusedError, match=unsupported_feature):
        await _dispatch_with_fake_broker(monkeypatch, **dispatch_kwargs)


@pytest.mark.asyncio
async def test_runtime_delegation_dispatch_port_refusal_names_only_unwired_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OMN-15482: a wired field set beside an unwired one is not blamed.

    system_prompt rides the bus command now, so a request that also sets the
    unwired ``model`` is refused for ``model`` alone, and the refusal no longer
    promises the field is coming.
    """
    _install_refusal_class(monkeypatch)
    with pytest.raises(_StubRefusedError) as refusal:
        await _dispatch_with_fake_broker(
            monkeypatch,
            system_prompt="Answer tersely.",
            model="caller-chosen-model",
        )

    message = str(refusal.value)
    assert "model is not supported" in message
    assert "system_prompt" not in message
    assert "not yet supported" not in message


def test_normalize_result_payload_flattens_delegation_event_shape() -> None:
    payload = {
        "topic": "onex.evt.omnibase-infra.delegation-completed.v1",
        "payload": {
            "model_used": "local-qwen-coder-30b",
            "content": "ok",
            "quality_passed": True,
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "latency_ms": 125,
        },
    }

    normalized = _normalize_result_payload(
        status="completed",
        payload=payload,
        error_message=None,
    )

    assert normalized["status"] == "completed"
    assert normalized["content"] == "ok"
    assert normalized["model_name"] == "local-qwen-coder-30b"
    assert normalized["quality_gate_passed"] is True
    assert normalized["input_tokens"] == 3
    assert normalized["output_tokens"] == 4
    assert normalized["delegation_latency_ms"] == 125


@pytest.mark.parametrize(
    ("payload", "expected_cost_usd"),
    [
        (
            {
                "final_attempt_cost": 0.00137,
                "cumulative_attempt_cost": 0.00182,
                "cost_usd": 0.0,
            },
            0.00182,
        ),
        ({"final_attempt_cost": 0.00137}, 0.00137),
        (
            {
                "final_attempt_cost": 0.00137,
                "cumulative_attempt_cost": 0.0,
            },
            0.00137,
        ),
        (
            {
                "final_attempt_cost": 0.0,
                "cumulative_attempt_cost": 0.0,
            },
            0.0,
        ),
    ],
)
def test_normalize_result_payload_promotes_measured_attempt_cost(
    payload: dict[str, object],
    expected_cost_usd: float,
) -> None:
    """The delegate-skill boundary exposes the workflow's measured actual cost.

    ``cumulative_attempt_cost`` owns total actual cost when present, including an
    explicit zero.  A terminal from a single-attempt workflow only carries
    ``final_attempt_cost``, which is the compatible fallback.
    """
    normalized = _normalize_result_payload(
        status="completed",
        payload=payload,
        error_message=None,
    )

    assert normalized["cost_usd"] == pytest.approx(expected_cost_usd)


# ---------------------------------------------------------------------------
# OMN-15471: provider provenance must never be the hardcoded literal "local".
#
# These drive the real normalizer (`_normalize_result_payload`) with the real
# wire shape of `onex.evt.omnibase-infra.delegation-completed.v1` as read back
# from the onex-dev lane, because the defect only appears for a payload that
# has NO `provider` key -- which is every genuine terminal. A fixture that
# supplies `provider` cannot reproduce it.
# ---------------------------------------------------------------------------

_GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)

# Verbatim field set of the live delegation-completed payload for correlation
# a4000001-0000-4000-8000-000000000001 (onex-dev, 2026-07-30T04:49:52Z),
# trimmed to the fields this normalizer reads. Note: no "provider" key.
_LIVE_CLOUD_TERMINAL: dict[str, object] = {
    "correlation_id": "a4000001-0000-4000-8000-000000000001",
    "task_type": "test",
    "model_used": "gemini-2.5-flash",
    "endpoint_url": _GEMINI_ENDPOINT,
    "quality_passed": True,
    "quality_score": 1.0,
    "latency_ms": 4188,
    "prompt_tokens": 115,
    "completion_tokens": 130,
    "cost_tier_name": "cheap_cloud",
    "final_attempt_cost": 0.00049,
}


def test_cloud_routed_terminal_never_reports_local_provenance() -> None:
    """A Gemini-routed terminal must not be stamped as a local-provider run.

    RED before OMN-15471: `_normalize_result_payload` defaulted
    `delegated_to` to the literal "local" whenever the payload had no
    `provider` key, so this asserted "local" != "local" and failed.
    """
    normalized = _normalize_result_payload(
        status="completed",
        payload=dict(_LIVE_CLOUD_TERMINAL),
        error_message=None,
    )

    # The load-bearing assertion: the false claim is gone.
    assert normalized["delegated_to"] != "local"
    # And the value is the actual resolved endpoint, not a fabricated class.
    assert normalized["delegated_to"] == _GEMINI_ENDPOINT
    # The rest of the flattening is unchanged.
    assert normalized["model_name"] == "gemini-2.5-flash"
    assert normalized["quality_gate_passed"] is True


def test_cloud_routed_terminal_provenance_survives_the_nested_wire_shape() -> None:
    """The same guarantee holds through the legacy double-nested envelope."""
    normalized = _normalize_result_payload(
        status="completed",
        payload={
            "topic": "onex.evt.omnibase-infra.delegation-completed.v1",
            "payload": dict(_LIVE_CLOUD_TERMINAL),
        },
        error_message=None,
    )

    assert normalized["delegated_to"] != "local"
    assert normalized["delegated_to"] == _GEMINI_ENDPOINT


def test_local_routed_terminal_still_resolves_to_the_local_endpoint() -> None:
    """The fix is not "always say cloud" -- a local backend stays identifiable."""
    normalized = _normalize_result_payload(
        status="completed",
        payload={
            "model_used": "Qwen3.6-35B-A3B",
            "endpoint_url": "http://127.0.0.1:8001/v1/chat/completions",
            "cost_tier_name": "local",
            "quality_passed": True,
        },
        error_message=None,
    )

    assert normalized["delegated_to"] == "http://127.0.0.1:8001/v1/chat/completions"
    assert "generativelanguage.googleapis.com" not in str(normalized["delegated_to"])


def test_explicit_upstream_provider_stamp_wins() -> None:
    """An explicit producer-supplied `provider` is authoritative."""
    normalized = _normalize_result_payload(
        status="completed",
        payload={
            "provider": "cloud-gemini-pro",
            "endpoint_url": _GEMINI_ENDPOINT,
            "cost_tier_name": "cheap_cloud",
        },
        error_message=None,
    )

    assert normalized["delegated_to"] == "cloud-gemini-pro"


def test_provenance_falls_back_to_the_resolved_tier_when_endpoint_is_absent() -> None:
    """With no endpoint identity, the routing tier is the remaining real fact."""
    normalized = _normalize_result_payload(
        status="completed",
        payload={"model_used": "gemini-2.5-flash", "cost_tier_name": "cheap_cloud"},
        error_message=None,
    )

    assert normalized["delegated_to"] == "cheap_cloud"


def test_absent_provenance_stays_absent_rather_than_fabricated() -> None:
    """No provenance signal must yield an empty value, not a deployment class.

    An empty string is falsy, so
    `handler_delegate_skill._response_from_result` (`delegated_to or
    endpoint_url or ""`) still falls through its own chain. A fabricated
    "local" would short-circuit it -- that was the OMN-15471 mechanism.
    """
    normalized = _normalize_result_payload(
        status="failed",
        payload={"failure_reason": "no configured endpoint"},
        error_message="no configured endpoint",
    )

    assert normalized["delegated_to"] == ""
    assert normalized["delegated_to"] != "local"


def test_existing_delegated_to_is_never_overwritten() -> None:
    """The local dispatch port already stamps `delegated_to`; preserve it."""
    normalized = _normalize_result_payload(
        status="completed",
        payload={
            "delegated_to": "local-qwen-coder-30b",
            "endpoint_url": _GEMINI_ENDPOINT,
        },
        error_message=None,
    )

    assert normalized["delegated_to"] == "local-qwen-coder-30b"


def test_no_hardcoded_deployment_class_default_in_the_normalizer() -> None:
    """Mechanism guard: the literal default cannot be reintroduced silently.

    Per the rule-vs-mechanism standard, the behavioural tests above are
    necessary but not sufficient -- a future edit could reinstate the literal
    on a sibling field and every assertion above would still pass.

    This walks the module AST rather than grepping text, so it pins the
    executable construct (``<mapping>.get(<key>, "local"|"cloud")`` fed into a
    ``setdefault``) and is not satisfied or broken by prose that merely quotes
    the removed line -- the docstring of ``_resolve_delegation_provenance``
    deliberately does quote it.
    """
    import ast
    from pathlib import Path

    import omnibase_infra.handlers.handler_delegation_dispatch_port as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    fabricated = {"local", "cloud", "remote", "unknown"}
    offending: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "get":
            continue
        if len(node.args) != 2:
            continue
        default = node.args[1]
        if isinstance(default, ast.Constant) and default.value in fabricated:
            offending.append(ast.unparse(node))

    assert offending == [], (
        "OMN-15471: provenance must be derived from the terminal payload's own "
        "resolved fields, never defaulted to a fabricated deployment class; "
        f"found {offending}"
    )


@pytest.mark.asyncio
async def test_final_evidence_sink_receives_the_actual_raw_terminal_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final capture keeps the consumed envelope, not the port's normalized view."""

    route = _route(
        package_name="omnimarket",
        terminal_events=(
            "onex.evt.omnimarket.delegation-completed.v1",
            "onex.evt.omnimarket.delegation-failed.v1",
        ),
    )
    correlation_id = uuid4()
    raw_terminal = (
        b'{"event_type":"onex.evt.omnimarket.delegation-completed.v1",'
        b'"correlation_id":"' + str(correlation_id).encode() + b'",'
        b'"payload":{"payload":{"content":"ok"}}}'
    )
    observed: list[object] = []

    class FakeRuntimeBus:
        environment = "test"
        bootstrap_servers = "localhost:9092"

    class FakeBroker:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        async def dispatch_request(
            self,
            command: ModelDispatchBusCommand,
            *,
            terminal_observer: object | None = None,
        ) -> tuple[object, ModelDispatchBusTerminalResult]:
            terminal = TerminalPayload(
                payload={"payload": {"content": "ok"}},
                topic=route.terminal_events[0],
                raw_envelope=raw_terminal,
                partition=3,
                offset="17",
            )
            if terminal_observer is not None:
                await terminal_observer(terminal)  # type: ignore[operator]
            return route, ModelDispatchBusTerminalResult(
                correlation_id=command.correlation_id,
                status="completed",
                payload=terminal.payload,
                completed_at=datetime.now(UTC),
            )

    async def sink(evidence: object) -> None:
        observed.append(evidence)

    monkeypatch.setattr(
        "omnibase_infra.handlers.handler_delegation_dispatch_port.RuntimePatternBBroker",
        FakeBroker,
    )
    monkeypatch.setattr(
        "omnibase_infra.handlers.handler_delegation_dispatch_port.resolve_bounded_delegation_route",
        lambda **_kwargs: None,
    )
    port = RuntimeDelegationDispatchPort(
        FakeRuntimeBus(),  # type: ignore[arg-type]
        routes={"delegation.orchestrate": route},
        terminal_evidence_sink=sink,
        terminal=HandlerDelegationDispatchTerminal(),
    )

    result = await port.dispatch(
        prompt="prove the actual terminal boundary",
        task_type="document",
        correlation_id=correlation_id,
        max_tokens=32,
        source_file_path=None,
        source_session_id=None,
        wait=True,
        tenant_id="tenant-k1-k6",
    )

    evidence = observed.pop()
    assert evidence.raw_envelope == raw_terminal  # type: ignore[union-attr]
    assert evidence.encoding == "utf-8"  # type: ignore[union-attr]
    assert evidence.topic == route.terminal_events[0]  # type: ignore[union-attr]
    assert evidence.partition == 3  # type: ignore[union-attr]
    assert evidence.offset == "17"  # type: ignore[union-attr]
    assert evidence.correlation_id == correlation_id  # type: ignore[union-attr]
    assert evidence.tenant_id == "tenant-k1-k6"  # type: ignore[union-attr]
    # The normal response is intentionally a separate derived view.
    assert json.dumps(result, sort_keys=True).encode() != raw_terminal


@pytest.mark.asyncio
async def test_final_evidence_sink_requires_the_actual_dispatch_tenant() -> None:
    async def sink(_evidence: object) -> None:
        raise AssertionError("sink must not be called before tenant validation")

    port = RuntimeDelegationDispatchPort(
        object(),  # type: ignore[arg-type]
        terminal_evidence_sink=sink,
        terminal=HandlerDelegationDispatchTerminal(),
    )

    with pytest.raises(ValueError, match="requires the actual dispatch tenant_id"):
        await port.dispatch(
            prompt="missing tenant",
            task_type="document",
            correlation_id=uuid4(),
            max_tokens=None,
            source_file_path=None,
            source_session_id=None,
            wait=True,
        )

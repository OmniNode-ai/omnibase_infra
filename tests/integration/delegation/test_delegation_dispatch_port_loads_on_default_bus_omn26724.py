# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-26724 -- a runtime that names no poll interval still loads the delegation port.

The candidate render/wiring smoke boots the runtime family on a kind cluster
whose manifests (the k8s lane) set no ``KAFKA_MAX_POLL_INTERVAL_MS``. That
runtime built its Kafka config from the model default, a 300 s poll interval,
which caps the consume dispatch deadline at 255 s. The delegate-skill class
ceiling (240 s) plus its terminal delivery margin (60 s) is 300 s, so
``RuntimeDelegationDispatchPort`` refused the class at wiring and
``omninode-runtime-effects`` crash-looped until the entrypoint's retry bound
(run 46866405954, ``node_delegate_skill_orchestrator`` auto-wiring failure).

The compose lanes each carry ``1800000`` in their own env, which is why
``test_omn19558_consume_deadline_covers_delegate_skill_budget`` never saw it:
it reads the compose catalog. This test reads the other lane, the one with no
env at all, built the way ``auto_configure`` builds the bus config.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from omnibase_infra.event_bus.models.config.model_kafka_event_bus_config import (
    ModelKafkaEventBusConfig,
)
from omnibase_infra.handlers.handler_delegation_dispatch_port import (
    RuntimeDelegationDispatchPort,
)
from omnibase_infra.handlers.handler_delegation_dispatch_terminal import (
    HandlerDelegationDispatchTerminal,
)
from omnibase_infra.protocols.protocol_pattern_b_broker_transport import (
    ProtocolPatternBBrokerTransport,
)
from tests.helpers.cli_registry_stand_in import (
    install_stand_in_registry,
    wiring_authority,
)

pytestmark = pytest.mark.integration

# The shipped task-class contract: ceiling 240 s, terminal delivery margin 60 s.
_CLASS_BUDGET_SECONDS = 240 + 60


def _bus_on(config: ModelKafkaEventBusConfig) -> ProtocolPatternBBrokerTransport:
    return cast("ProtocolPatternBBrokerTransport", SimpleNamespace(config=config))


def _config_with_no_poll_interval_in_env(
    monkeypatch: pytest.MonkeyPatch,
) -> ModelKafkaEventBusConfig:
    """The bus config a k8s runtime pod builds: constructor plus env overrides."""
    monkeypatch.delenv("KAFKA_MAX_POLL_INTERVAL_MS", raising=False)
    return ModelKafkaEventBusConfig(
        bootstrap_servers="redpanda:9092", environment="local"
    ).apply_environment_overrides()


def test_the_default_dispatch_deadline_covers_the_class_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config_with_no_poll_interval_in_env(monkeypatch)
    assert config.effective_dispatch_deadline_seconds >= _CLASS_BUDGET_SECONDS


def test_the_delegation_port_loads_on_the_default_bus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_stand_in_registry(monkeypatch, wiring_authority())
    config = _config_with_no_poll_interval_in_env(monkeypatch)
    RuntimeDelegationDispatchPort(
        _bus_on(config), terminal=HandlerDelegationDispatchTerminal()
    )


def test_a_300_second_poll_interval_is_still_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: the port refuses the interval the pods used to run."""
    from omnibase_infra.errors import ProtocolConfigurationError

    install_stand_in_registry(monkeypatch, wiring_authority())
    monkeypatch.delenv("KAFKA_MAX_POLL_INTERVAL_MS", raising=False)
    config = ModelKafkaEventBusConfig(
        bootstrap_servers="redpanda:9092",
        environment="local",
        max_poll_interval_ms=300_000,
    )
    assert config.effective_dispatch_deadline_seconds < _CLASS_BUDGET_SECONDS
    with pytest.raises(ProtocolConfigurationError):
        RuntimeDelegationDispatchPort(
            _bus_on(config), terminal=HandlerDelegationDispatchTerminal()
        )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the kernel router subscribes the topic the core mixin publishes.

``MixinContractPublisher.publish_deregistration`` (omnibase_core) publishes
``CONTRACT_DEREGISTERED_EVENT``. The kernel used to subscribe a different string
(``onex.evt.platform.contract-deregistered.v1``) for the contract registry router,
so a deregistration was published to a topic nobody read and the subscribed topic
had no publisher.
"""

from __future__ import annotations

import inspect
import re

import pytest

from omnibase_core.models.events.contract_registration import (
    CONTRACT_DEREGISTERED_EVENT,
)
from omnibase_infra.runtime import service_kernel

pytestmark = pytest.mark.unit

_PLATFORM_TOPIC = "onex.evt.platform.contract-deregistered.v1"


def _kernel_deregistered_topic_expression() -> str:
    source = inspect.getsource(service_kernel)
    match = re.search(
        r"contract_deregistered_topic = (.+?)\n\s+node_heartbeat", source, re.S
    )
    assert match is not None, "kernel no longer binds contract_deregistered_topic"
    return match.group(1)


def test_kernel_subscribes_the_topic_the_mixin_publishes() -> None:
    expression = _kernel_deregistered_topic_expression()
    assert "provision_deregistered_topic" in expression, expression
    assert "SUFFIX_CONTRACT_DEREGISTERED" not in expression, expression


def test_the_mixin_topic_is_not_the_old_platform_topic() -> None:
    # Positive control: the two strings really differ, so the check above is
    # not satisfied by renaming nothing.
    assert CONTRACT_DEREGISTERED_EVENT != _PLATFORM_TOPIC


def test_router_dispatches_the_topic_the_mixin_publishes() -> None:
    # The kernel subscribes CONTRACT_DEREGISTERED_EVENT; the router must parse a
    # message from it as a deregistration, or the subscription drops every one.
    from omnibase_core.models.events.contract_registration import (
        ModelContractDeregisteredEvent,
    )
    from omnibase_infra.runtime.contract_registration_event_router import (
        ContractRegistrationEventRouter,
    )

    router = ContractRegistrationEventRouter.__new__(ContractRegistrationEventRouter)
    assert (
        router._determine_event_type(CONTRACT_DEREGISTERED_EVENT)
        is ModelContractDeregisteredEvent
    )


def test_reducer_contract_declares_archetype_and_no_dead_subscription() -> None:
    from pathlib import Path

    import yaml

    import omnibase_infra.nodes.node_contract_registry_reducer as pkg

    contract = yaml.safe_load(
        (Path(pkg.__file__).parent / "contract.yaml").read_text(encoding="utf-8")
    )
    # The omnibase_core no-I/O hook reads node_type or descriptor.node_archetype
    # against compute|effect|reducer|orchestrator; REDUCER_GENERIC alone is refused.
    assert contract["descriptor"]["node_archetype"] == "reducer"
    assert _PLATFORM_TOPIC not in contract["event_bus"]["subscribe_topics"]

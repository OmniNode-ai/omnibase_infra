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
    assert "CONTRACT_DEREGISTERED_EVENT" in expression, expression
    assert "SUFFIX_CONTRACT_DEREGISTERED" not in expression, expression


def test_the_mixin_topic_is_not_the_old_platform_topic() -> None:
    # Positive control: the two strings really differ, so the check above is
    # not satisfied by renaming nothing.
    assert CONTRACT_DEREGISTERED_EVENT != _PLATFORM_TOPIC

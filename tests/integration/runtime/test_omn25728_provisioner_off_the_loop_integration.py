# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The real RuntimeHostProcess boot path builds the provisioner off the loop (OMN-25728).

Unlike the unit tests, the builder here is the real one: the loop thread is
recorded from inside ``TopicProvisioner.__init__``, the constructor that walks
the contracts root.
"""

from __future__ import annotations

import threading
from typing import cast

import pytest

from omnibase_infra.event_bus.service_topic_manager import TopicProvisioner
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from tests.unit.runtime.test_omn17857_pattern_b_boot_topic_provision import (
    _COMMAND_TOPIC,
    _build_process,
    _EphemeralLaneBroker,
)

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_real_builder_is_invoked_on_a_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real ``_build_kafka_topic_provisioner`` runs off the loop thread."""
    lane = _EphemeralLaneBroker()
    process = _build_process(monkeypatch, lane)
    loop_thread = threading.current_thread()
    built_on: list[threading.Thread] = []
    real_builder = type(process)._build_kafka_topic_provisioner

    def _recording_builder(self: RuntimeHostProcess) -> TopicProvisioner | None:
        built_on.append(threading.current_thread())
        real_builder(self)
        return cast("TopicProvisioner", lane)

    monkeypatch.setattr(
        type(process), "_build_kafka_topic_provisioner", _recording_builder
    )

    await process._provision_pattern_b_command_topic(_COMMAND_TOPIC)

    assert built_on, "the provisioner build never ran"
    assert built_on[0] is not loop_thread

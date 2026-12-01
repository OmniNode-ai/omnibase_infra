# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The Pattern B command-topic provisioner is built off the event loop (OMN-20413).

``TopicProvisioner.__init__`` scans every contract for topics; a composed boot
saw that scan hold the loop for 1.191s (loop_hold_over_bound).
"""

from __future__ import annotations

import threading

import pytest

from tests.unit.runtime.test_omn17857_pattern_b_boot_topic_provision import (
    _COMMAND_TOPIC,
    _build_process,
    _EphemeralLaneBroker,
)

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_provisioner_build_runs_on_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lane = _EphemeralLaneBroker()
    process = _build_process(monkeypatch, lane)
    build_threads: list[int] = []

    def _build() -> _EphemeralLaneBroker:
        build_threads.append(threading.get_ident())
        return lane

    monkeypatch.setattr(process, "_build_kafka_topic_provisioner", _build)

    await process._provision_pattern_b_command_topic(_COMMAND_TOPIC)

    assert build_threads, "provisioner was never built"
    assert build_threads[0] != threading.get_ident()
    assert lane.provisioned == [_COMMAND_TOPIC]

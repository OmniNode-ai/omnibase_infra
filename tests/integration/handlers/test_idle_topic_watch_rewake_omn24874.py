# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The idle-topic watch reads a request again until a wake holds (OMN-24874).

Runs the real ``watch_for_first_records`` loop against an in-process consumer that
keeps a position per partition, as a broker consumer does: a pause stops delivery
and a seek moves the position, so the request is delivered again only when the
watch seeks back to it and resumes.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest
from aiokafka.structs import TopicPartition

from omnibase_infra.handlers import kafka_idle_topic_watches as idle_module

pytestmark = pytest.mark.integration

TOPIC = "onex.cmd.test.omn24874-rewake.v1"


class PositionedConsumer:
    """Holds one record at an offset; delivers it from the current position."""

    def __init__(self, partition: TopicPartition, offset: int) -> None:
        self.partition = partition
        self.log_offset = offset
        self.position = 0
        self.paused = False

    async def getmany(self, timeout_ms: int = 0) -> dict[TopicPartition, list[Any]]:
        await asyncio.sleep(0)
        if self.paused or self.position > self.log_offset:
            return {}
        self.position = self.log_offset + 1
        return {self.partition: [SimpleNamespace(offset=self.log_offset)]}

    def pause(self, *_: TopicPartition) -> None:
        self.paused = True

    def resume(self, *_: TopicPartition) -> None:
        self.paused = False

    def seek(self, _: TopicPartition, offset: int) -> None:
        self.position = offset


async def test_failed_wakes_are_retried_from_the_request_until_one_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(idle_module, "WAKE_RETRY_BACKOFF_SECONDS", 0.0)
    partition = TopicPartition(TOPIC, 0)
    consumer = PositionedConsumer(partition, 7)
    answers = [False, False, True]
    asked: list[str] = []

    async def on_first_record(topic: str) -> bool:
        asked.append(topic)
        return answers.pop(0)

    await asyncio.wait_for(
        idle_module.watch_for_first_records(
            cast("Any", consumer), [partition], on_first_record, 10
        ),
        timeout=5,
    )

    assert asked == [TOPIC] * 3

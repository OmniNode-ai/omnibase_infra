# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A refused topic create prints the broker error on the console CI reads (OMN-26693).

Run 46613352625 of ``deliver-dev-candidate-to-staging`` printed "Failed to
create topic <name>: RuntimeError" 818 times. This test drives the real
``TopicProvisioner`` against an admin client that answers the way the broker
does (a response carrying ``topic_errors``), renders every record through a
plain console formatter that drops ``extra`` as CI's does, and holds that the
broker's code and message are in the printed line.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from aiokafka.admin import NewTopic

from omnibase_infra.event_bus.service_topic_manager import TopicProvisioner

REQUEST_TIMED_OUT = 7


class _Admin:
    def __init__(self, **_kwargs: object) -> None:
        pass

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def describe_cluster(self) -> dict[str, object]:
        return {"brokers": [{"node_id": 1, "host": "b", "port": 9092}]}

    async def describe_topics(
        self, topics: Sequence[str] | None = None
    ) -> list[dict[str, object]]:
        return []

    async def create_topics(self, new_topics: Sequence[NewTopic]) -> SimpleNamespace:
        return SimpleNamespace(
            throttle_time_ms=0,
            topic_errors=[(new_topics[0].name, REQUEST_TIMED_OUT, "timed out")],
        )


class _TopicAlreadyExistsError(Exception):
    pass


@pytest.mark.integration
async def test_console_line_for_a_refused_create_carries_the_broker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "redpanda:9092")
    monkeypatch.delenv("KAFKA_SECURITY_PROTOCOL", raising=False)
    monkeypatch.delenv("KAFKA_SASL_MECHANISM", raising=False)
    node_dir = tmp_path / "node_example"
    node_dir.mkdir()
    lines = [
        "name: node_example",
        "version: 1.0.0",
        "namespace: onex.stamped",
        "event_bus:",
        "  publish_topics:",
        "    - onex.evt.fixture.event-0.v1",
        "published_events:",
        '  - topic: "onex.evt.fixture.event-0.v1"',
        '    event_type: "ExampleEvent"',
        "    topic_config:",
        "      partitions: 1",
        "      replication_factor: 1",
    ]
    (node_dir / "contract.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    target = logging.getLogger("omnibase_infra.event_bus.service_topic_manager")
    target.addHandler(handler)
    try:
        with patch.dict(
            "sys.modules",
            {
                "aiokafka": MagicMock(),
                "aiokafka.admin": MagicMock(
                    AIOKafkaAdminClient=_Admin, NewTopic=NewTopic
                ),
                "aiokafka.errors": MagicMock(
                    TopicAlreadyExistsError=_TopicAlreadyExistsError
                ),
            },
        ):
            await TopicProvisioner(
                bootstrap_servers="broker:9092", contracts_root=tmp_path
            ).ensure_provisioned_topics_exist()
    finally:
        target.removeHandler(handler)

    printed = stream.getvalue()
    assert "Failed to create topic" in printed
    assert "[Error 7]" in printed
    assert "timed out" in printed

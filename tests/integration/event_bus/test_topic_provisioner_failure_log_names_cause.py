# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A failed topic create names the broker's cause in the log line itself.

The provisioner job and every CI step use a plain console formatter, which
drops the structured ``error`` field. The message text must therefore carry
the sanitized broker error beside the exception class name.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from omnibase_infra.event_bus.service_topic_manager import TopicProvisioner

_BROKER_MESSAGE = "[Error 41] NOT_CONTROLLER: broker refused CreateTopics"


class _FailingAdmin:
    """Stand-in admin client whose connection fails with a broker message."""

    def __init__(self, **_: object) -> None:
        pass

    async def start(self) -> None:
        raise RuntimeError(_BROKER_MESSAGE)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_failed_create_log_message_carries_broker_cause(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    contracts = tmp_path / "contracts"
    contracts.mkdir()
    provisioner = TopicProvisioner(
        bootstrap_servers="localhost:9092", contracts_root=contracts
    )

    with (
        patch("aiokafka.admin.AIOKafkaAdminClient", _FailingAdmin),
        caplog.at_level(
            logging.WARNING, logger="omnibase_infra.event_bus.service_topic_manager"
        ),
    ):
        created = await provisioner.ensure_topic_exists(
            "onex.evt.test.failure-log.v1", correlation_id=uuid4()
        )

    assert created is False
    messages = [r.getMessage() for r in caplog.records]
    failed = [m for m in messages if m.startswith("Failed to create topic")]
    assert failed, messages
    assert "RuntimeError" in failed[0]
    assert "NOT_CONTROLLER" in failed[0]

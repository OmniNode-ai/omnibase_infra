# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for runner health CLI.

Ticket: OMN-6013
"""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from omnibase_infra.observability.runner_health.cli_runner_health import main
from omnibase_infra.observability.runner_health.model_runner_health_snapshot import (
    ModelRunnerHealthSnapshot,
)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cli_default_summary(capsys: pytest.CaptureFixture[str]) -> None:
    mock_snapshot = ModelRunnerHealthSnapshot(
        correlation_id=uuid4(),
        collected_at=datetime.now(tz=UTC),
        runners=(),
        total_runners=0,
        healthy_count=0,
        degraded_count=0,
        host="192.168.86.201",
        host_disk_percent=25.0,
    )
    with patch(
        "omnibase_infra.observability.runner_health.cli_runner_health.RunnerHealthCollector"
    ) as mock_cls:
        instance = mock_cls.return_value
        instance.collect = AsyncMock(return_value=mock_snapshot)
        result = await main([])

    assert result == 0
    captured = capsys.readouterr()
    assert "Runner Health:" in captured.out


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    mock_snapshot = ModelRunnerHealthSnapshot(
        correlation_id=uuid4(),
        collected_at=datetime.now(tz=UTC),
        runners=(),
        total_runners=0,
        healthy_count=0,
        degraded_count=0,
        host="192.168.86.201",
        host_disk_percent=25.0,
    )
    with patch(
        "omnibase_infra.observability.runner_health.cli_runner_health.RunnerHealthCollector"
    ) as mock_cls:
        instance = mock_cls.return_value
        instance.collect = AsyncMock(return_value=mock_snapshot)
        result = await main(["--json"])

    assert result == 0
    captured = capsys.readouterr()
    assert '"correlation_id"' in captured.out


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cli_alert_healthy(capsys: pytest.CaptureFixture[str]) -> None:
    mock_snapshot = ModelRunnerHealthSnapshot(
        correlation_id=uuid4(),
        collected_at=datetime.now(tz=UTC),
        runners=(),
        total_runners=10,
        healthy_count=10,
        degraded_count=0,
        host="192.168.86.201",
        host_disk_percent=25.0,
    )
    with patch(
        "omnibase_infra.observability.runner_health.cli_runner_health.RunnerHealthCollector"
    ) as mock_cls:
        instance = mock_cls.return_value
        instance.collect = AsyncMock(return_value=mock_snapshot)
        result = await main(["--alert"])

    assert result == 0
    captured = capsys.readouterr()
    assert "healthy" in captured.out.lower()
    assert "No alert" in captured.out

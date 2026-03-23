# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Tests for runner health collector.

Ticket: OMN-6012
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from omnibase_infra.observability.runner_health.enum_runner_health_state import (
    EnumRunnerHealthState,
)
from omnibase_infra.observability.runner_health.runner_health_collector import (
    RunnerHealthCollector,
)


@pytest.mark.unit
class TestRunnerHealthCollector:
    @pytest.fixture
    def handler(self) -> RunnerHealthCollector:
        return RunnerHealthCollector(
            github_org="OmniNode-ai",
            runner_host="192.168.86.201",
            runner_count=10,
            runner_prefix="omninode-runner",
        )

    def test_classify_healthy(self, handler: RunnerHealthCollector) -> None:
        state = handler._classify_runner(
            github_status="online",
            github_busy=False,
            docker_status="healthy",
            docker_uptime="Up 2 hours (healthy)",
        )
        assert state == EnumRunnerHealthState.HEALTHY

    def test_classify_github_offline_docker_healthy(
        self, handler: RunnerHealthCollector
    ) -> None:
        state = handler._classify_runner(
            github_status="offline",
            github_busy=False,
            docker_status="healthy",
            docker_uptime="Up 1 hour (healthy)",
        )
        assert state == EnumRunnerHealthState.GITHUB_OFFLINE

    def test_classify_crash_loop(self, handler: RunnerHealthCollector) -> None:
        state = handler._classify_runner(
            github_status="offline",
            github_busy=False,
            docker_status="restarting",
            docker_uptime="Restarting (1) 5 seconds ago",
        )
        assert state == EnumRunnerHealthState.CRASH_LOOPING

    def test_classify_missing(self, handler: RunnerHealthCollector) -> None:
        state = handler._classify_runner(
            github_status="offline",
            github_busy=False,
            docker_status="not_found",
            docker_uptime="",
        )
        assert state == EnumRunnerHealthState.MISSING

    @pytest.mark.asyncio
    async def test_collect_with_mocked_sources(
        self, handler: RunnerHealthCollector
    ) -> None:
        github_data: list[dict[str, object]] = [
            {"name": "omninode-runner-1", "status": "online", "busy": False},
            {"name": "omninode-runner-2", "status": "offline", "busy": False},
        ]
        docker_data: dict[str, dict[str, str]] = {
            "omninode-runner-1": {
                "status": "healthy",
                "uptime": "Up 2h (healthy)",
            },
            "omninode-runner-2": {
                "status": "restarting",
                "uptime": "Restarting (1) 5s ago",
            },
        }

        with (
            patch.object(
                handler,
                "_fetch_github_runners",
                new_callable=AsyncMock,
                return_value=github_data,
            ),
            patch.object(
                handler,
                "_fetch_docker_status",
                new_callable=AsyncMock,
                return_value=docker_data,
            ),
            patch.object(
                handler,
                "_fetch_host_disk",
                new_callable=AsyncMock,
                return_value=38.0,
            ),
        ):
            snapshot = await handler.collect(correlation_id=uuid4())

        assert snapshot.total_runners == 2
        assert snapshot.healthy_count == 1
        assert snapshot.degraded_count == 1
        assert snapshot.runners[1].state == EnumRunnerHealthState.CRASH_LOOPING

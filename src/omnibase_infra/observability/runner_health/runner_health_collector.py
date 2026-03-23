# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Runner health collector.

Collects runner status from two sources:
1. GitHub API (``gh api orgs/<org>/actions/runners``)
2. SSH to CI host (``docker ps -a --filter name=<prefix>``)

Cross-references the two to compute ``EnumRunnerHealthState`` per runner.

Ticket: OMN-6012
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from uuid import UUID

from omnibase_infra.observability.runner_health.enum_runner_health_state import (
    EnumRunnerHealthState,
)
from omnibase_infra.observability.runner_health.model_runner_health_snapshot import (
    ModelRunnerHealthSnapshot,
)
from omnibase_infra.observability.runner_health.model_runner_status import (
    ModelRunnerStatus,
)


class RunnerHealthCollector:
    """Collects runner health from GitHub API + SSH Docker inspection."""

    def __init__(
        self,
        github_org: str,
        runner_host: str,
        runner_count: int,
        runner_prefix: str = "omninode-runner",
    ) -> None:
        self._github_org = github_org
        self._runner_host = runner_host
        self._runner_count = runner_count
        self._runner_prefix = runner_prefix

    def _classify_runner(
        self,
        github_status: str,
        github_busy: bool,
        docker_status: str,
        docker_uptime: str,
    ) -> EnumRunnerHealthState:
        """Classify runner health state from GitHub + Docker signals.

        Decision order matters -- most severe conditions checked first.

        Args:
            github_status: GitHub API runner status (online/offline).
            github_busy: Whether runner is currently executing a job.
            docker_status: Docker container health status.
            docker_uptime: Docker ps status string.

        Returns:
            Computed health state.
        """
        if docker_status == "not_found":
            return EnumRunnerHealthState.MISSING
        if (
            "restarting" in docker_status.lower()
            or "restarting" in docker_uptime.lower()
        ):
            return EnumRunnerHealthState.CRASH_LOOPING
        if docker_status not in ("healthy", "running"):
            return EnumRunnerHealthState.DOCKER_UNHEALTHY
        if github_status == "offline":
            return EnumRunnerHealthState.GITHUB_OFFLINE
        return EnumRunnerHealthState.HEALTHY

    async def _fetch_github_runners(self) -> list[dict[str, object]]:
        """Fetch runner status from GitHub API via gh CLI.

        Returns:
            List of dicts with name, status, busy keys.
        """
        proc = await asyncio.create_subprocess_exec(
            "gh",
            "api",
            f"/orgs/{self._github_org}/actions/runners",
            "--jq",
            ".runners[] | {name, status, busy}",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        runners: list[dict[str, object]] = []
        for line in stdout.decode().strip().splitlines():
            if line.strip():
                runners.append(json.loads(line))
        return runners

    async def _fetch_docker_status(self) -> dict[str, dict[str, str]]:
        """Fetch Docker container status via SSH to runner host.

        Returns:
            Dict mapping container name to {status, uptime}.
        """
        cmd = (
            f"docker ps -a --filter 'name={self._runner_prefix}' "
            f"--format '{{{{.Names}}}}\\t{{{{.Status}}}}'"
        )
        proc = await asyncio.create_subprocess_exec(
            "ssh",
            self._runner_host,
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        result: dict[str, dict[str, str]] = {}
        for line in stdout.decode().strip().splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                name, uptime = parts
                status = (
                    "healthy"
                    if "(healthy)" in uptime
                    else ("restarting" if "Restarting" in uptime else "running")
                )
                result[name] = {"status": status, "uptime": uptime}
        return result

    async def _fetch_host_disk(self) -> float:
        """Fetch host disk usage percentage via SSH.

        Returns:
            Disk usage as a float percentage (0-100), or 0.0 on error.
        """
        proc = await asyncio.create_subprocess_exec(
            "ssh",
            self._runner_host,
            "df --output=pcent / | tail -1 | tr -d ' %'",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await proc.communicate()
        try:
            return float(stdout.decode().strip())
        except ValueError:
            return 0.0

    async def collect(self, correlation_id: UUID) -> ModelRunnerHealthSnapshot:
        """Collect runner health from all sources and build snapshot.

        Args:
            correlation_id: Trace correlation ID for this collection.

        Returns:
            Point-in-time health snapshot of all runners.
        """
        github_runners, docker_statuses, disk_pct = await asyncio.gather(
            self._fetch_github_runners(),
            self._fetch_docker_status(),
            self._fetch_host_disk(),
        )

        statuses: list[ModelRunnerStatus] = []
        for gh in github_runners:
            name = str(gh["name"])
            docker = docker_statuses.get(name, {"status": "not_found", "uptime": ""})
            state = self._classify_runner(
                github_status=str(gh["status"]),
                github_busy=bool(gh["busy"]),
                docker_status=docker["status"],
                docker_uptime=docker["uptime"],
            )
            statuses.append(
                ModelRunnerStatus(
                    name=name,
                    github_status=str(gh["status"]),
                    github_busy=bool(gh["busy"]),
                    docker_status=docker["status"],
                    docker_uptime=docker["uptime"],
                    state=state,
                )
            )

        healthy = sum(1 for s in statuses if s.state == EnumRunnerHealthState.HEALTHY)

        return ModelRunnerHealthSnapshot(
            correlation_id=correlation_id,
            collected_at=datetime.now(tz=UTC),
            runners=tuple(statuses),
            total_runners=len(statuses),
            healthy_count=healthy,
            degraded_count=len(statuses) - healthy,
            host=self._runner_host,
            host_disk_percent=disk_pct,
        )


__all__: list[str] = ["RunnerHealthCollector"]

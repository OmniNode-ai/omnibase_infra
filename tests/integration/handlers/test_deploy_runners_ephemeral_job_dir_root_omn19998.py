# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: an ephemeral pool's ``<prefix>-eph`` request resolves its host row's job directory root.

``deploy-runners.sh --ephemeral`` hands the deploy effect ``<prefix>-eph`` while ``config/runner_fleet.yaml``
declares the row under ``<prefix>``. The handler matched the row on the exact prefix, so an ephemeral pool of a host
that declares a ``job_dir_host_root`` lost it and prepared no job directories. The shipped fleet file is read through
the real loader, and the handler is the shipped one; only the ssh transport is replaced.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_deploy_runners import HandlerDeployRunners
from omnibase_infra.models.model_deploy_runners_request import ModelDeployRunnersRequest
from omnibase_infra.models.model_runner_lab_host_table_result import (
    ModelRunnerLabHostTableResult,
)
from omnibase_infra.observability.runner_health.model_runner_fleet_config import (
    load_runner_fleet_config,
)
from tests.helpers.runner_volumes import roomy_volumes

ROOT = Path(__file__).resolve().parents[3]
FLEET = ROOT / "config" / "runner_fleet.yaml"
# The shipped compose is only read for its registration variable names; the rendered services are supplied below.
COMPOSE = ROOT / "docker" / "docker-compose.runners-hp053-ci-runner.yml"
HOST = "h053"
PREFIX = "hp053-ci-runner"


def _declared_root() -> str:
    row = next(
        h
        for h in load_runner_fleet_config(FLEET).hosts
        if h.host == HOST and h.runner_name_prefix == PREFIX
    )
    assert row.job_dir_host_root is not None
    return row.job_dir_host_root


def _request(prefix: str) -> ModelDeployRunnersRequest:
    return ModelDeployRunnersRequest(
        host=HOST,
        host_dir="/srv/runners",
        compose_file=str(COMPOSE),
        prefix=prefix,
        count=1,
        secondary=True,
        fleet_config=str(FLEET),
    )


class RecordingHostHandler(HandlerDeployRunners):
    """The real handler with ssh replaced by a host that records what it was told to create."""

    def __init__(self, service: str, tmp_source: str) -> None:
        self.created: dict[str, tuple[int, str]] = {}
        self._rendered = json.dumps(
            {
                "services": {
                    service: {
                        "environment": {"TMPDIR": "/scratch/tmp"},
                        "volumes": [
                            {
                                "type": "bind",
                                "source": tmp_source,
                                "target": "/scratch/tmp",
                            }
                        ],
                    }
                }
            }
        )

    async def _converge_lab_host_table(
        self, request: ModelDeployRunnersRequest, timeout: int
    ) -> ModelRunnerLabHostTableResult:
        return ModelRunnerLabHostTableResult(success=True)

    async def _remote(self, host: str, command: str, timeout: int) -> str:
        if "df -Pk" in command:
            return roomy_volumes(command)  # OMN-28173: covered by its own test
        if "compose" in command and "config" in command:
            return self._rendered
        if " install " in f" {command} ":
            tokens = shlex.split(command.split("; ")[-1])
            self.created[tokens[-1]] = (
                int(tokens[tokens.index("-o") + 1]),
                tokens[tokens.index("-m") + 1],
            )
            return ""
        match = re.search(r"stat -c '%F:%u:%a' -- (\S+)", command)
        assert match is not None, command
        owner, mode = self.created[shlex.split(match.group(1))[0]]
        return f"directory:{owner}:{mode}\n"


@pytest.mark.integration
def test_the_eph_request_resolves_the_persistent_rows_job_dir_root() -> None:
    root = _declared_root()
    assert HandlerDeployRunners._job_dir_root(_request(PREFIX)) == root
    assert HandlerDeployRunners._job_dir_root(_request(f"{PREFIX}-eph")) == root


@pytest.mark.integration
def test_a_prefix_the_row_does_not_declare_resolves_no_root() -> None:
    """Control: the suffix strip widens the match by the infix alone, never to another pool's row."""
    assert HandlerDeployRunners._job_dir_root(_request("other-pool")) is None
    assert HandlerDeployRunners._job_dir_root(_request("other-pool-eph")) is None
    assert HandlerDeployRunners._job_dir_root(_request(f"{PREFIX}-eph-eph")) is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_deploy_effect_prepares_the_eph_runners_job_dir_under_the_fleet_root() -> (
    None
):
    root = _declared_root()
    source = f"{root}/eph-1/tmp"
    handler = RecordingHostHandler(f"{PREFIX}-eph-1", source)

    result = await handler.handle(_request(f"{PREFIX}-eph"))

    assert result.success is True, result.error_message
    assert source in handler.created

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19998: the prepare effect reads an ephemeral pool's ``<prefix>-eph-N`` services.

``deploy-runners.sh --ephemeral`` stands a pool up from its ``-ephemeral`` compose, whose services and compose project
carry the ``-eph`` infix. The effect looked up ``<prefix>-N`` and failed the live proof with RUNNER-TMP-DISCOVERY.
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
from tests.helpers.runner_volumes import roomy_volumes

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "deploy-runners.sh"
COMPOSE = (
    ROOT / "docker" / "docker-compose.runners-hp051-omnibase-ci-runner-ephemeral.yml"
)
POOL = "hp051-omnibase-ci-runner"
TMP_SOURCE = "/mnt/h051-nvme/runners/tmp-eph-1"


class FakeHostHandler(HandlerDeployRunners):
    def __init__(self) -> None:
        self.commands: list[str] = []
        self.dirs: dict[str, tuple[int, str]] = {}
        self._rendered = json.dumps(
            {
                "services": {
                    f"{POOL}-eph-1": {
                        "environment": {"TMPDIR": "/scratch/tmp"},
                        "volumes": [
                            {
                                "type": "bind",
                                "source": TMP_SOURCE,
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
        self.commands.append(command)
        if "compose" in command and "config" in command:
            return self._rendered
        if " install " in f" {command} ":
            tokens = shlex.split(command.split("; ")[-1])
            self.dirs[tokens[-1]] = (
                int(tokens[tokens.index("-o") + 1]),
                tokens[tokens.index("-m") + 1],
            )
            return ""
        match = re.search(r"stat -c '%F:%u:%a' -- (\S+)", command)
        assert match is not None, command
        owner, mode = self.dirs[shlex.split(match.group(1))[0]]
        return f"directory:{owner}:{mode}\n"


@pytest.mark.asyncio
async def test_ephemeral_services_are_found_under_the_eph_project() -> None:
    handler = FakeHostHandler()
    result = await handler.handle(
        ModelDeployRunnersRequest(
            host="h051",
            host_dir="/srv/runners",
            compose_file=str(COMPOSE),
            prefix=f"{POOL}-eph",
            count=1,
        )
    )

    assert result.success is True, result.error_message
    assert TMP_SOURCE in handler.dirs
    assert any(f"-p {POOL}-eph " in command for command in handler.commands)


def test_the_script_hands_the_effect_the_ephemeral_prefix() -> None:
    """Control: the request's prefix carries the infix, so the lookup above is what production sends."""
    request_line = next(
        line
        for line in SCRIPT.read_text(encoding="utf-8").splitlines()
        if "--arg prefix" in line and "node_deploy_runners" in line
    )
    assert '--arg prefix "${RUNNER_NAME_PREFIX}${EPHEMERAL_INFIX}"' in request_line

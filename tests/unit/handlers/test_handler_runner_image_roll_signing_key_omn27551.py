# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-27551: a pool roll reads the signing key before it renders a Compose file that requires it.

The omnibase-ci pool on the lab primary host declares ``LOCAL_LLM_SHARED_SECRET`` with a ``:?`` guard. A host whose
``docker/.env`` was converged away (OMN-24239) holds no value, so a ``compose config`` that does not first read the
key from the settings store fails to interpolate, and the cached-credentials probe of a tokenless roll then refuses
every runner. The read-only drift render keeps the key out of its script.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnibase_infra.handlers.handler_runner_image_roll import HandlerRunnerImageRoll
from omnibase_infra.models.model_runner_image_roll_request import (
    ModelRunnerImageRollRequest,
)
from omnibase_infra.models.model_runner_lab_host_table_policy import (
    ModelRunnerLabHostTablePolicy,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
POLICY = ModelRunnerLabHostTablePolicy()
PREFIX = "hp051-omnibase-ci-runner"
KEY_READ = POLICY.store_read_fragment((POLICY.signing_key_setting,))


class _Recording(HandlerRunnerImageRoll):
    def __init__(self) -> None:
        self.seen: list[str] = []

    async def _remote(
        self, host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        self.seen.append(script)
        return 0, "cached"


def _request() -> ModelRunnerImageRollRequest:
    return ModelRunnerImageRollRequest.model_validate(
        {
            "host": "h051",
            "prefix": PREFIX,
            "repo_root": ROOT,
            "fleet_config": ROOT / "config/runner_fleet.yaml",
        }
    )


def test_the_pool_compose_requires_the_key_the_roll_must_read() -> None:
    compose = (ROOT / "docker/docker-compose.runners-hp051-omnibase-ci-runner.yml").read_text()
    assert f"${{{POLICY.signing_key_setting}:?" in compose


def test_the_cached_credentials_probe_reads_the_signing_key_before_it_renders() -> None:
    roll = _Recording()
    asyncio.run(
        roll._require_cached_credentials(
            _request(), (f"{PREFIX}-1",), ("RUNNER_TOKEN",)
        )
    )
    (script,) = roll.seen
    assert KEY_READ in script
    assert script.index(KEY_READ) < script.index("config --format json")


def test_the_render_check_reads_the_signing_key_before_it_renders() -> None:
    roll = _Recording()
    roll.seen.clear()

    async def remote(
        _host: str, script: str, *, stdin: bytes | None = None, timeout: int = 30
    ) -> tuple[int, str]:
        roll.seen.append(script)
        return 0, f"{PREFIX}-1\n"

    roll._remote = remote  # type: ignore[method-assign]
    asyncio.run(roll._verify_compose(_request(), (f"{PREFIX}-1",), ("RUNNER_TOKEN",)))
    (script,) = roll.seen
    assert script.index(KEY_READ) < script.index("config --format json")

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The deploy agent's settings store read, from a worker thread that runs its own loop (OMN-27465)."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from omnibase_infra.handlers import util_runtime_lane_store as module

pytestmark = pytest.mark.integration

_NAMES = ("ONEX_SETTINGS_STORE_KIND", "ONEX_SETTINGS_STORE_KEY_PREFIX")
_ENV = {
    "ALLOWED": "x",
    "INFISICAL_ADDR": "http://store.invalid",
    "INFISICAL_PROJECT_ID": "00000000-0000-0000-0000-000000000001",
    "INFISICAL_ENVIRONMENT_SLUG": "dev",
    "INFISICAL_CLIENT_ID": "id",
    "INFISICAL_CLIENT_SECRET": "synthetic",
}


class _Store:
    async def get_secret(self, name: str) -> str:
        await asyncio.sleep(0)
        return f"value-of-{name}"


def test_agent_thread_with_its_own_loop_reads_the_store(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        module, "deploy_store_declaration", lambda execution: ("/shared/env", _NAMES)
    )
    monkeypatch.setattr(module, "_infisical_store", lambda *a, **k: _Store())
    execution = SimpleNamespace(
        ENV_ALLOWED_LANES="ALLOWED",
        parse_allowed_lanes=lambda raw: raw,
        is_lab_dev_fence=lambda lanes: True,
    )

    async def agent_loop() -> dict[str, str]:
        return module.deploy_store_settings(execution, _ENV)

    with caplog.at_level(logging.WARNING), ThreadPoolExecutor(max_workers=1) as pool:
        got = pool.submit(asyncio.run, agent_loop()).result(timeout=30)
    assert set(got) == set(_NAMES)
    assert "HOST_STORE_READ_FAILED" not in caplog.text

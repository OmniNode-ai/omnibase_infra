# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2025 OmniNode Team
"""deploy_store_settings reads the store from inside a running event loop (OMN-27465)."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from omnibase_infra.handlers import util_runtime_lane_store as module

pytestmark = pytest.mark.unit

_NAMES = ("ONEX_SETTINGS_STORE_KIND", "ONEX_SETTINGS_STORE_KEY_PREFIX")
_ENV = {
    "ALLOWED": "x",
    "INFISICAL_ADDR": "http://store",
    "INFISICAL_PROJECT_ID": "00000000-0000-0000-0000-000000000001",
    "INFISICAL_ENVIRONMENT_SLUG": "dev",
    "INFISICAL_CLIENT_ID": "id",
    "INFISICAL_CLIENT_SECRET": "secret",
}


class _FakeStore:
    async def get_secret(self, name: str) -> str:
        return f"value-of-{name}"


def _execution() -> SimpleNamespace:
    return SimpleNamespace(
        ENV_ALLOWED_LANES="ALLOWED",
        parse_allowed_lanes=lambda raw: raw,
        is_lab_dev_fence=lambda lanes: True,
    )


@pytest.fixture(autouse=True)
def _wire(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        module, "deploy_store_declaration", lambda execution: ("/shared/env", _NAMES)
    )
    monkeypatch.setattr(module, "_infisical_store", lambda *a, **k: _FakeStore())


def test_reads_outside_a_loop() -> None:
    got = module.deploy_store_settings(_execution(), _ENV)
    assert set(got) == set(_NAMES)


def test_reads_inside_a_running_loop(caplog: pytest.LogCaptureFixture) -> None:
    async def main() -> dict[str, str]:
        return module.deploy_store_settings(_execution(), _ENV)

    with caplog.at_level(logging.WARNING):
        got = asyncio.run(main())
    assert set(got) == set(_NAMES)
    assert "HOST_STORE_READ_FAILED" not in caplog.text


def test_failed_read_with_unset_names_raises_naming_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise ConnectionError("down")

    monkeypatch.setattr(module, "_infisical_store", boom)
    env = {**_ENV, "ONEX_SETTINGS_STORE_KIND": "infisical"}
    with pytest.raises(module.DeployStoreReadError) as err:
        module.deploy_store_settings(_execution(), env)
    assert "ONEX_SETTINGS_STORE_KEY_PREFIX" in str(err.value)
    assert "ONEX_SETTINGS_STORE_KIND" not in str(err.value)

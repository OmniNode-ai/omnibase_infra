# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A lab lane deploy reads its declared settings from the settings store (OMN-24239).

Operator rulings 2026-12-08T13:10:12Z and 13:15:15Z move every host env file into the
settings store; a host keeps only the store address and its identity. The /mcp mount's
allow-lists were put in the deploy agent's operator env file by hand on 2026-12-08
(OMN-27043). ``_compose_env`` now reads them from the store for every compose command
of the lab dev agent, over the file, and never for any other agent. Every value here
is synthetic.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from deploy_agent import executor as executor_mod
from deploy_agent.executor import EnumRuntimeLane, active_deploy_lane

pytestmark = pytest.mark.unit

HOSTS, ORIGINS = "ONEX_MCP_ALLOWED_HOSTS", "ONEX_MCP_ALLOWED_ORIGINS"
STORE_NAMES = (
    "ONEX_SETTINGS_STORE_KIND",
    "ONEX_SETTINGS_STORE_ADDRESS",
    "ONEX_SETTINGS_STORE_PORT",
    "ONEX_SETTINGS_STORE_DATABASE",
    "ONEX_SETTINGS_STORE_KEY_PREFIX",
    "ONEX_SETTINGS_STORE_LOGIN",
    "ONEX_SETTINGS_STORE_PASSWORD",
)
STORED = {
    HOSTS: "synthetic-host:*",
    ORIGINS: "http://synthetic-origin:*",
    **{name: f"synthetic-{name.lower()}" for name in STORE_NAMES},
}
BOOTSTRAP = {
    "INFISICAL_ADDR": "http://store.invalid:8880",
    "INFISICAL_PROJECT_ID": "00000000-0000-4000-8000-000000000000",
    "INFISICAL_ENVIRONMENT_SLUG": "dev",
    "INFISICAL_CLIENT_ID": "synthetic-id",
    "INFISICAL_CLIENT_SECRET": "synthetic-secret",
}


class _Store:
    """The settings store: holds ``held`` and records every name asked for."""

    def __init__(self, held: dict[str, str]) -> None:
        self.held = held
        self.asked: list[str] = []
        self.located: list[dict[str, str]] = []

    async def get_secret(self, name: str) -> str | None:
        self.asked.append(name)
        return self.held.get(name)


@pytest.fixture
def lane_store() -> Any:
    return executor_mod.load_dev_boot_guard("handlers.util_runtime_lane_store")


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, lane_store: Any) -> _Store:
    held = _Store(dict(STORED))

    def build(identity: dict[str, str], **where: str) -> _Store:
        held.located.append(where)
        return held

    monkeypatch.setattr(lane_store, "_infisical_store", build)
    return held


def _lab(**extra: str) -> dict[str, str]:
    fence = f"{EnumRuntimeLane.DEV.value},{EnumRuntimeLane.STABILITY_TEST.value}"
    return {executor_mod.ENV_ALLOWED_LANES: fence, **BOOTSTRAP, **extra}


def test_the_lab_dev_agent_reads_both_lists_from_the_host_store_folder(
    store: _Store, lane_store: Any
) -> None:
    assert lane_store.deploy_store_settings(executor_mod, _lab()) == STORED
    assert sorted(store.asked) == sorted(STORED)
    (where,) = store.located
    assert where == {
        "host": BOOTSTRAP["INFISICAL_ADDR"],
        "project_id": BOOTSTRAP["INFISICAL_PROJECT_ID"],
        "environment_slug": "dev",
        "secret_path": "/shared/env",
    }


@pytest.mark.parametrize(
    "fence",
    [EnumRuntimeLane.PROD.value, EnumRuntimeLane.STABILITY_TEST.value, ""],
)
def test_any_other_agent_reads_nothing(
    store: _Store, lane_store: Any, fence: str
) -> None:
    environ = {**BOOTSTRAP, executor_mod.ENV_ALLOWED_LANES: fence}
    assert lane_store.deploy_store_settings(executor_mod, environ) == {}
    assert store.asked == []


def test_a_missing_bootstrap_name_reads_nothing_and_names_it(
    store: _Store, lane_store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    environ = _lab(**STORED)
    del environ["INFISICAL_ENVIRONMENT_SLUG"]
    with caplog.at_level(logging.WARNING):
        assert lane_store.deploy_store_settings(executor_mod, environ) == {}
    assert store.asked == []
    assert "INFISICAL_ENVIRONMENT_SLUG" in caplog.text


def test_a_missing_bootstrap_name_with_unset_declared_names_raises_naming_them(
    store: _Store, lane_store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    environ = _lab()
    del environ["INFISICAL_ENVIRONMENT_SLUG"]
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(lane_store.DeployStoreReadError) as err,
    ):
        lane_store.deploy_store_settings(executor_mod, environ)
    assert store.asked == []
    assert HOSTS in str(err.value)
    assert "INFISICAL_ENVIRONMENT_SLUG" in caplog.text
    assert "synthetic" not in caplog.text


def test_a_name_the_store_lacks_is_left_to_the_environment_and_named(
    store: _Store, lane_store: Any, caplog: pytest.LogCaptureFixture
) -> None:
    del store.held[ORIGINS]
    with caplog.at_level(logging.WARNING):
        assert lane_store.deploy_store_settings(executor_mod, _lab()) == {
            name: value for name, value in STORED.items() if name != ORIGINS
        }
    assert ORIGINS in caplog.text
    assert "synthetic" not in caplog.text


def test_compose_env_takes_the_store_over_the_operator_env_file(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in _lab(**{HOSTS: "stale-file-value"}).items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(ORIGINS, raising=False)
    monkeypatch.setattr(executor_mod, "_dev_broker_policy_env", lambda env: {})
    with active_deploy_lane(EnumRuntimeLane.DEV):
        env = executor_mod._compose_env()
    assert env[HOSTS] == STORED[HOSTS]
    assert env[ORIGINS] == STORED[ORIGINS]


def test_compose_env_of_a_prod_agent_never_takes_a_lab_setting(
    store: _Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in {**BOOTSTRAP, executor_mod.ENV_ALLOWED_LANES: "prod"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv(HOSTS, raising=False)
    with active_deploy_lane(EnumRuntimeLane.PROD):
        assert HOSTS not in executor_mod._compose_env()
    assert store.asked == []

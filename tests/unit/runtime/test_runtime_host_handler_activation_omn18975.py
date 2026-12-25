# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The runtime host honours a handler contract's activation block (OMN-18975).

A runtime member with no database URL reported the db handler as failed, so the
health page read it DEGRADED. These tests drive the real discovery and populate
steps with the real db handler contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.runtime.registry.registry_protocol_binding import (
    RegistryProtocolBinding,
)
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from tests.helpers.runtime_helpers import make_runtime_config

pytestmark = pytest.mark.unit

_DB_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/contracts/handlers/db/handler_contract.yaml"
)
# Nothing listens on port 1, so a member that has this URL tries and fails.
_UNREACHABLE_DSN = "postgresql://user@127.0.0.1:1/none"


async def _populated_host(config: dict[str, object]) -> RuntimeHostProcess:
    host = RuntimeHostProcess(config=config, handler_registry=RegistryProtocolBinding())
    await host._discover_or_wire_handlers()
    await host._populate_handlers_from_registry()
    return host


@pytest.fixture(autouse=True)
def _no_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNIBASE_INFRA_DB_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_db_contract_activation_requires_the_database_url() -> None:
    activation = yaml.safe_load(_DB_CONTRACT.read_text())["activation"]

    assert activation["optional"] is True
    assert activation["required_env"] == ["OMNIBASE_INFRA_DB_URL"]


@pytest.mark.asyncio
async def test_member_without_database_url_skips_db_and_does_not_fail_it() -> None:
    host = await _populated_host(make_runtime_config())

    assert "db" not in host._failed_handlers
    assert "db" not in host._handlers
    assert "http" in host._handlers


@pytest.mark.asyncio
async def test_member_with_database_url_that_fails_is_still_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMNIBASE_INFRA_DB_URL", _UNREACHABLE_DSN)

    host = await _populated_host(make_runtime_config())

    assert "db" in host._failed_handlers

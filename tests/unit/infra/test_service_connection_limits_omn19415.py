# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-19415: a service's pools take the limit the settings store holds."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models.model_db_pool_limit import ModelDbPoolLimit
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[3] / "src" / "omnibase_infra"
DECLARATION = yaml.safe_load(
    (SRC / "contracts" / "db_connection_limits.yaml").read_text()
)
MAIN = DECLARATION["services"]["omninode-runtime"]
POOLS_PER_COPY = sum(MAIN["pools"].values())


async def _read(
    document: object, *, server_limit: int = 200, profile: str = "main"
) -> ModelDbPoolLimit:
    store = MagicMock()
    store.read_current = AsyncMock(
        return_value=None if document is None else {"document": document}
    )
    return await ModelDbPoolLimit.read(
        "db_handler",
        5,
        read_server_limit=AsyncMock(return_value=server_limit),
        environ={"RUNTIME_PROFILE": profile},
        store=store,
    )


def _entry(pool_max_size: int, copies: int = 2) -> dict[str, object]:
    return {
        "services": {
            "omninode-runtime": {
                "pool_max_size": pool_max_size,
                "rollout_copies": copies,
            }
        }
    }


async def test_the_pool_takes_the_stored_limit() -> None:
    limit = await _read(_entry(3))
    assert (limit.max_size, limit.stored) == (3, True)


async def test_limits_that_fill_the_server_exactly_fit() -> None:
    total = 3 * POOLS_PER_COPY * 2
    limit = await _read(_entry(3), server_limit=total)
    assert limit.max_size == 3


async def test_the_refusal_names_the_sum_and_the_server_limit() -> None:
    total = 3 * POOLS_PER_COPY * 2
    with pytest.raises(ProtocolConfigurationError) as refusal:
        await _read(_entry(3), server_limit=total - 1)
    assert str(total) in str(refusal.value)
    assert str(total - 1) in str(refusal.value)


@pytest.mark.parametrize(
    ("document", "profile"),
    [(None, "main"), ({"services": {}}, "main"), (_entry(3), "effects")],
)
async def test_without_a_stored_limit_the_pool_keeps_its_bound(
    document: object, profile: str
) -> None:
    limit = await _read(document, profile=profile)
    assert (limit.max_size, limit.stored) == (5, False)


@pytest.mark.parametrize("document", [_entry(0), {}])
async def test_an_invalid_record_is_refused(document: object) -> None:
    with pytest.raises(ProtocolConfigurationError):
        await _read(document)


def test_every_declared_pool_of_the_main_runtime_asks_for_its_limit() -> None:
    source = "\n".join(path.read_text() for path in SRC.rglob("*.py"))
    asked = set(
        re.findall(
            r'(?:resolve_pool_max_size\(|open_limited_pool[(,])\s*"([a-z_]+)"', source
        )
    )
    assert asked == set(MAIN["pools"])


def test_the_declaration_holds_no_limit_value() -> None:
    assert set(MAIN) == {"runtime_profile", "pools"}


def test_the_dsn_config_takes_no_pool_size_from_the_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_POOL_MAX_SIZE", "99")
    monkeypatch.setenv("LIMIT_TEST_DB_URL", "postgresql://u:p@h:5432/d")
    config = ModelPostgresPoolConfig.from_env("LIMIT_TEST_DB_URL")
    assert config.max_size == ModelPostgresPoolConfig.model_fields["max_size"].default

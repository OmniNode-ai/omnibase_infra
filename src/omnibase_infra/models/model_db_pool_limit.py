# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A pool's connection limit, read from the settings store (OMN-19415).

``contracts/db_connection_limits.yaml`` declares which record holds each
service's limit and which pools the service opens. Before a declared pool opens,
the limits of every declared service, counted over every copy a rollout runs at
once, are summed against what the server admits, and a sum that does not fit is
refused.

With no store declared, an unreadable store, or no entry for this process's
service, the pool keeps the bound its caller passed and the check does not run.
A stored entry that does not validate is refused.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

import asyncpg
import yaml
from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ModelInfraErrorContext, ProtocolConfigurationError
from omnibase_infra.models.model_db_service_declaration import (
    ModelDbServiceDeclaration,
)
from omnibase_infra.models.model_db_service_limit import ModelDbServiceLimit
from omnibase_infra.models.operational_timeouts import TIMEOUTS
from omnibase_infra.runtime.models.model_postgres_pool_config import (
    ModelPostgresPoolConfig,
)
from omnibase_spi.protocols.storage import ProtocolOverlayStore

__all__ = ["ModelDbPoolLimit", "open_limited_pool", "resolve_pool_max_size"]

logger = logging.getLogger(__name__)

_DECLARATION = Path(__file__).parents[1] / "contracts" / "db_connection_limits.yaml"
_STORE_KIND_INPUT = "ONEX_SETTINGS_STORE_KIND"
# The declared-store resolver lives a layer above, so it is loaded by name.
_DECLARED_SOURCE = "omnimarket.handlers.overlay_store.declared_source"
# What the server keeps back from ordinary logins, read from the server itself.
_SERVER_LIMIT_SQL = (
    "SELECT current_setting('max_connections')::int"
    " - current_setting('superuser_reserved_connections')::int"
    " - COALESCE(current_setting('reserved_connections', true)::int, 0)"
)


class ModelDbPoolLimit(BaseModel):
    """The bound one pool opens with, and whether the settings store gave it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_size: int = Field(..., ge=1)
    stored: bool

    @classmethod
    async def read(
        cls,
        pool: str,
        unstored_max_size: int,
        *,
        read_server_limit: Callable[[], Awaitable[int]],
        environ: Mapping[str, str] | None = None,
        store: ProtocolOverlayStore | None = None,
    ) -> ModelDbPoolLimit:
        """The bound for one declared pool of this process.

        Raises:
            ProtocolConfigurationError: The pool is not declared, the stored
                entry is invalid, or the limits do not fit the server.
        """
        environ = os.environ if environ is None else environ
        unstored = cls(max_size=unstored_max_size, stored=False)
        declaration = yaml.safe_load(_DECLARATION.read_text(encoding="utf-8"))
        services = {
            name: ModelDbServiceDeclaration.model_validate(entry)
            for name, entry in declaration["services"].items()
        }
        profile = environ.get("RUNTIME_PROFILE", "").strip()
        own = next(
            (n for n, s in services.items() if s.runtime_profile == profile), None
        )
        if own is None:
            return unstored
        if pool not in services[own].pools:
            raise cls._refusal(f"pool {pool!r} is not declared for {own}")
        overlay = str(declaration["store_overlay"])
        stored = await cls._read_stored(overlay, environ, store)
        if own not in stored:
            logger.warning("db_connection_limit_unstored service=%s pool=%s", own, pool)
            return unstored
        limits: dict[str, ModelDbServiceLimit] = {}
        for name in services:
            if name in stored:
                try:
                    limits[name] = ModelDbServiceLimit.model_validate(stored[name])
                except ValueError as exc:
                    raise cls._refusal(
                        f"{overlay}: the entry for {name} is not a valid limit"
                    ) from exc
        total = sum(
            limit.pool_max_size
            * sum(services[name].pools.values())
            * limit.rollout_copies
            for name, limit in limits.items()
        )
        server_limit = await read_server_limit()
        if total > server_limit:
            raise cls._refusal(
                f"database connection limits do not fit: the declared services "
                f"can open {total} connections over a rollout and the server "
                f"admits {server_limit}"
            )
        return cls(max_size=limits[own].pool_max_size, stored=True)

    @classmethod
    async def _read_stored(
        cls,
        overlay: str,
        environ: Mapping[str, str],
        store: ProtocolOverlayStore | None,
    ) -> Mapping[str, object]:
        """The record's services, or nothing when there is none to read."""
        # A store client raises its own error types, so each outcome is taken as
        # a value: a store that does not answer never stops the boot.
        try:
            if store is None:
                if not environ.get(_STORE_KIND_INPUT, "").strip():
                    return {}
                source = importlib.import_module(_DECLARED_SOURCE)
                store = source.resolve_declared_overlay_store(
                    environ, bootstrap_overlay=False
                )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("db_connection_limit_unread error=%s", type(exc).__name__)
            return {}
        if store is None:
            return {}
        outcomes: list[object] = await asyncio.gather(
            asyncio.wait_for(
                store.read_current(overlay), TIMEOUTS.database_query_seconds
            ),
            return_exceptions=True,
        )
        record = outcomes[0]
        if isinstance(record, BaseException):
            logger.warning("db_connection_limit_unread error=%s", type(record).__name__)
            return {}
        if record is None:
            return {}
        document = record.get("document") if isinstance(record, Mapping) else None
        entries = document.get("services") if isinstance(document, Mapping) else None
        if not isinstance(entries, Mapping):
            raise cls._refusal(f"{overlay}: the record holds no services")
        return entries

    @staticmethod
    def _refusal(message: str) -> ProtocolConfigurationError:
        return ProtocolConfigurationError(
            message,
            context=ModelInfraErrorContext.with_correlation(
                transport_type=EnumInfraTransportType.DATABASE,
                operation="resolve_db_connection_limit",
            ),
        )


async def resolve_pool_max_size(
    pool: str,
    unstored_max_size: int,
    *,
    dsn: str | None = None,
    **connect: object,
) -> int:
    """The ``max_size`` a declared pool opens with.

    Args:
        pool: The pool's name in the declaration.
        unstored_max_size: The bound it has when the store gives none.
        dsn: The server to ask for its limit, or give asyncpg keywords instead.
        connect: asyncpg.connect keywords, used when there is no DSN.
    """

    async def _server_limit() -> int:
        connection = await asyncpg.connect(dsn, **connect)
        try:
            return int(await connection.fetchval(_SERVER_LIMIT_SQL))
        finally:
            await connection.close()

    limit = await ModelDbPoolLimit.read(
        pool, unstored_max_size, read_server_limit=_server_limit
    )
    return limit.max_size


async def open_limited_pool(pool: str, config: ModelPostgresPoolConfig) -> asyncpg.Pool:
    """Open a declared pool from its config, bounded by the stored limit."""
    # Loaded here: the provider's package imports this layer.
    from omnibase_infra.runtime.providers.provider_postgres_pool import (
        ProviderPostgresPool,
        _resolve_ssl_context,
    )

    max_size = await resolve_pool_max_size(
        pool,
        config.max_size,
        host=config.host,
        port=config.port,
        user=config.user,
        password=config.password,
        database=config.database,
        ssl=_resolve_ssl_context(config) or config.ssl_mode or None,
    )
    bounds = {"min_size": min(config.min_size, max_size), "max_size": max_size}
    return await ProviderPostgresPool(config.model_copy(update=bounds)).create()

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A database pool's connection limit, as the settings store holds it (OMN-19415).

``contracts/database_connection_limits.yaml`` names the key each pool reads. A pool
has no limit from code or a manifest: with no store declared, no answer or no
stored value, the read refuses and names the key.

A profile that states it has no settings store (``ONEX_SETTINGS_STORE_ABSENT``, the
laptop profile) has no limit of ours: its pools open at the database driver's own
default, and one log line per process says so.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from functools import cache
from importlib.resources import files
from inspect import signature
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ModelInfraErrorContext, ProtocolConfigurationError
from omnibase_infra.models.operational_timeouts import TIMEOUTS
from omnibase_spi.protocols.storage import ProtocolOverlayStore

if TYPE_CHECKING:
    import asyncpg

    from omnibase_infra.runtime.models.model_postgres_pool_config import (
        ModelPostgresPoolConfig,
    )

__all__ = ["ModelDbConnectionLimit"]

logger = logging.getLogger(__name__)


def _declaration() -> tuple[str, str, Mapping[str, Mapping[str, object]]]:
    """The overlay id, the value's field and each service's key."""
    contract = files("omnibase_infra") / "contracts/database_connection_limits.yaml"
    declared = yaml.safe_load(contract.read_text(encoding="utf-8"))
    return declared["overlay_id"], declared["field"], declared["services"]


def _refusal(message: str) -> ProtocolConfigurationError:
    context = ModelInfraErrorContext.with_correlation(
        transport_type=EnumInfraTransportType.DATABASE,
        operation="read_db_connection_limit",
    )
    return ProtocolConfigurationError(message, context=context)


def _open_store(environ: Mapping[str, str], overlay_id: str) -> ProtocolOverlayStore:
    """Open the settings store the process inputs name."""
    # Loaded at call time: the handlers package imports this module.
    from omnibase_infra.handlers.handler_consume_bound import (
        open_declared_settings_store,
    )

    _, opener = open_declared_settings_store(
        environ, asyncio.get_running_loop(), overlay_id=overlay_id
    )
    return opener()


def _cause(failure: BaseException) -> str:
    """Why the store was not read: our own words, else the failure's type alone."""
    # Loaded at call time, as in ``_open_store``.
    from omnibase_infra.handlers.handler_consume_bound import (
        ConsumeConcurrencyStoreError,
    )

    if isinstance(failure, ConsumeConcurrencyStoreError):
        return failure.message
    return type(failure).__name__


async def _read(environ: Mapping[str, str], overlay_id: str) -> object:
    return await _open_store(environ, overlay_id).read_current(overlay_id)


def _no_store_declared(environ: Mapping[str, str], overlay_id: str) -> bool:
    """Whether the profile states that it has no settings store."""
    # Loaded at call time, as in ``_open_store``.
    from omnibase_infra.handlers.handler_consume_bound import (
        declares_no_settings_store,
    )

    return declares_no_settings_store(environ, overlay_id=overlay_id)


def _driver_default() -> int:
    """The maximum the database driver gives a pool that names none."""
    from asyncpg import pool

    return int(signature(pool.create_pool).parameters["max_size"].default)


@cache
def _log_driver_default() -> None:
    """Say once per process that no limit of ours is in force."""
    logger.warning(
        "database pools open at the database driver's own default limit: "
        "reason=profile_declares_no_settings_store"
    )


class ModelDbConnectionLimit(BaseModel):
    """One declared service's stored connection limit."""

    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    service: str = Field(..., min_length=1)
    max_connections: int = Field(..., ge=1)

    @classmethod
    async def read(
        cls, service: str, environ: Mapping[str, str] | None = None
    ) -> ModelDbConnectionLimit:
        """One service's stored limit; the driver's own in a profile without a store.

        Raises:
            ProtocolConfigurationError: The service declares no key, the profile
                neither names a store nor states it has none, or the store holds no
                usable value under the key. The message names the key.
        """
        overlay_id, field, services = _declaration()
        if service not in services:
            raise _refusal(f"{service} declares no connection limit key")
        key = str(services[service]["key"])
        environ = os.environ if environ is None else environ
        try:
            if _no_store_declared(environ, overlay_id):
                _log_driver_default()
                return cls(service=service, max_connections=_driver_default())
        except ProtocolConfigurationError as exc:
            raise _refusal(f"no connection limit for {key}: {exc.message}") from None
        # A store client raises its own error types, so the outcome is taken as a
        # value; of its failure the type name is reported, never the backend's text.
        record: object = (
            await asyncio.gather(
                asyncio.wait_for(
                    _read(environ, overlay_id),
                    timeout=TIMEOUTS.database_query_seconds,
                ),
                return_exceptions=True,
            )
        )[0]
        if isinstance(record, BaseException):
            raise _refusal(
                f"no connection limit: the settings store could not be read for "
                f"{key} ({_cause(record)})"
            )
        document = record.get("document") if isinstance(record, Mapping) else None
        entry = document.get(service) if isinstance(document, Mapping) else None
        value = entry.get(field) if isinstance(entry, Mapping) else None
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise _refusal(f"no connection limit is stored under {key}")
        return cls(service=service, max_connections=value)

    def apply(self, config: ModelPostgresPoolConfig) -> ModelPostgresPoolConfig:
        """The pool config bounded by this limit."""
        return config.model_copy(
            update={
                "max_size": self.max_connections,
                "min_size": min(config.min_size, self.max_connections),
            }
        )

    @classmethod
    async def open_pool(cls, service: str, dsn: str) -> asyncpg.Pool:
        """A pool on ``dsn`` bounded by the stored limit of ``service``.

        Of the DSN's query parameters, ``sslmode`` and ``sslrootcert`` are kept.

        Raises:
            ProtocolConfigurationError: As :meth:`read`; no pool is opened.
            ValueError: The DSN names no host or no database.
        """
        from omnibase_infra.runtime.providers.provider_postgres_pool import (
            ProviderPostgresPool,
        )

        limit = await cls.read(service)
        floor = int(str(_declaration()[2][service]["min_connections"]))
        from omnibase_infra.runtime.models.model_postgres_pool_config import (
            ModelPostgresPoolConfig,
        )

        query = parse_qs(urlsplit(dsn).query)
        config = ModelPostgresPoolConfig.from_dsn(
            dsn,
            min_size=floor,
            ssl_mode=query.get("sslmode", [""])[-1],
            ssl_ca_file=query.get("sslrootcert", [""])[-1],
        )
        return await ProviderPostgresPool(limit.apply(config)).create()

    @classmethod
    async def contract_dependency(
        cls, config: ModelPostgresPoolConfig | None
    ) -> ModelPostgresPoolConfig:
        """The contract dependency pool's config, from the environment if none."""
        from omnibase_infra.runtime.models.model_postgres_pool_config import (
            ModelPostgresPoolConfig,
        )

        if config is None:
            config = ModelPostgresPoolConfig.from_env()
        return (await cls.read("contract_dependency")).apply(config)

    @classmethod
    def state_io_factory(
        cls, config: ModelPostgresPoolConfig
    ) -> Callable[[], Awaitable[asyncpg.Pool]]:
        """A pool factory that reads the state_io limit when the pool opens."""
        from omnibase_infra.runtime.providers.provider_postgres_pool import (
            ProviderPostgresPool,
        )

        async def _create() -> asyncpg.Pool:
            limit = await cls.read("state_io")
            floor = _declaration()[2]["state_io"]["min_connections"]
            floored = config.model_copy(update={"min_size": int(str(floor))})
            return await ProviderPostgresPool(limit.apply(floored)).create()

        return _create

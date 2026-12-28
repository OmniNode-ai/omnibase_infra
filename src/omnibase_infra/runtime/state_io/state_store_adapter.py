# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Async CAS-backed adapter for the state_io runtime dispatch seam (OMN-14208).

Backs the opt-in ``state_io`` contract binding wired in
``omnibase_infra.runtime.auto_wiring.handler_wiring``. Stores one durable row
per ``correlation_id`` — the only key every leg of a multi-leg orchestrator
workflow carries on the wire — with an integer ``version`` column for
optimistic concurrency (see ``omnibase_infra.utils.util_retry_optimistic``).

Opaque by design: ``payload`` is passed through as raw JSON text end-to-end.
This adapter never decodes its business shape — the contract-declared codec
that understands the payload's structure lives with the orchestrator handler
(omnimarket), not here. ``tenant_id`` / ``state`` / ``in_flight`` are
denormalized top-level columns the wiring seam extracts from well-known
top-level keys on the opaque payload so staleness sweeps can filter/index
without decoding it.

``CONTEXTVAR_STATE_IO_ROWS`` is the cross-repo seam: the omnimarket-side
workflow-state proxy imports this SAME ContextVar object (via a lazy,
ImportError-tolerant import) to read the row the wiring loaded before
``handle()`` runs. It is a load-time input only — the mutated payload is
handed back via the contract-declared codec's ``flush(cid)`` bridge
(OMN-14208 pair-verify M1), not by writing back into this ContextVar. Do not
rename or re-instantiate it — a second ``ContextVar`` instance with the same
name is a different object and breaks the seam silently.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from uuid import UUID

import asyncpg

from omnibase_infra.enums import EnumInfraTransportType
from omnibase_infra.errors import ModelInfraErrorContext, RuntimeHostError
from omnibase_infra.errors.repository import (
    RepositoryContractError,
    RepositoryExecutionError,
)

logger = logging.getLogger(__name__)
PoolFactory = Callable[[], Awaitable[asyncpg.Pool]]

# Defense-in-depth: table name comes from contract YAML (state_io.table), not
# user input, but is still interpolated into SQL — validate it the same way
# idempotency/store_postgres.py validates its configured table name.
_TABLE_NAME_PATTERN = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

_DEFAULT_STALE_TTL_SECONDS = 900
_STALE_TTL_ENV = "DELEGATION_STALE_TTL_SECONDS"

# Cross-repo seam ContextVar. Value is unconditionally set (never left as the
# default None) for the duration of a state_io-wired dispatch, keyed by the
# envelope's correlation_id, to `(payload_json, version)` — `payload_json` is
# `None` (not a missing key) when no row exists yet, so "no row for this
# correlation_id" is distinguishable from "state_io is not active on this
# dispatch" (ContextVar still at its unset default).
CONTEXTVAR_STATE_IO_ROWS: ContextVar[dict[str, tuple[str | None, int]] | None] = (
    ContextVar("onex_state_io_rows", default=None)
)


class StateStoreAdapter:
    """Async load/seed/CAS-update adapter over one state_io-declared table.

    Table shape (see
    ``docker/migrations/forward/090_create_delegation_workflow_state.sql``, and
    ``102_create_session_phase_state.sql`` for a ``session_id``-keyed reducer
    table). The key column name is ``key_column`` (default ``correlation_id``)::

        <key_column>   TEXT PRIMARY KEY
        tenant_id      TEXT NOT NULL
        state          TEXT NOT NULL
        in_flight      BOOLEAN NOT NULL DEFAULT FALSE
        payload        JSONB NOT NULL
        version        INTEGER NOT NULL DEFAULT 0
        created_at / updated_at TIMESTAMPTZ

    The asyncpg pool is created lazily on first use through an injected
    pool factory (guarded by an
    ``asyncio.Lock`` so concurrent first-dispatches don't race to open two
    pools) rather than eagerly at wiring time, matching the opt-in nature of
    the seam — no connection is attempted until a state_io-declaring contract
    actually dispatches.
    """

    def __init__(
        self,
        dsn: str,
        *,
        table: str,
        key_column: str = "correlation_id",
        pool_factory: PoolFactory | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            dsn: PostgreSQL connection string (resolved by the caller from
                the contract-declared database's env var — never defaulted
                here; a missing DSN is a wiring-time fail-closed error, not
                an adapter-level concern).
            table: Table name (contract-declared ``state_io.table``).
            key_column: Primary-key column holding the row key (contract-declared
                ``state_io.key``). Defaults to ``correlation_id`` — the only key
                a multi-leg orchestrator's every leg carries, and the shape of
                migration 090's ``delegation_workflow_state``. OMN-16924: a
                REDUCER folds per DOMAIN entity, not per request, so its durable
                row is keyed on the entity id its wire payload carries (e.g.
                ``session_id``) and its table names that column accordingly. The
                declared key names BOTH the wire field and this column, so a
                contract cannot declare a key it then reads from a different
                column.
            pool_factory: Injected coroutine factory that constructs the
                asyncpg pool. This keeps connection construction owned by the
                runtime provider layer instead of the adapter.

        Raises:
            RepositoryContractError: If ``table`` or ``key_column`` is not a
                valid identifier.
        """
        if not _TABLE_NAME_PATTERN.match(table):
            raise RepositoryContractError(
                f"Invalid state_io table name: {table!r} — must match "
                r"^[a-zA-Z_][a-zA-Z0-9_]*$",
                op_name="__init__",
                table=table,
            )
        if not _TABLE_NAME_PATTERN.match(key_column):
            raise RepositoryContractError(
                f"Invalid state_io key column: {key_column!r} — must match "
                r"^[a-zA-Z_][a-zA-Z0-9_]*$",
                op_name="__init__",
                table=table,
            )
        self._dsn = dsn
        self._table = table
        self._key_column = key_column
        self._pool_factory = pool_factory
        self._pool: asyncpg.Pool | None = None
        self._pool_lock = asyncio.Lock()

    async def _get_pool(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool
        async with self._pool_lock:
            if self._pool is None:
                if self._pool_factory is None:
                    raise RepositoryContractError(
                        "StateStoreAdapter requires an injected pool_factory",
                        op_name="_get_pool",
                        table=self._table,
                    )
                self._pool = await self._pool_factory()
                if self._pool is None:
                    raise RepositoryExecutionError(
                        "state_io pool factory returned None",
                        op_name="_get_pool",
                        table=self._table,
                        context=self._context("_get_pool", None),
                    )
        return self._pool

    async def close(self) -> None:
        """Close the underlying pool, if one was ever created."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def _context(
        self, operation: str, correlation_id: str | None
    ) -> ModelInfraErrorContext:
        parsed_correlation_id: UUID | None = None
        if correlation_id is not None:
            try:
                parsed_correlation_id = UUID(correlation_id)
            except ValueError:
                parsed_correlation_id = None
        return ModelInfraErrorContext.with_correlation(
            correlation_id=parsed_correlation_id,
            transport_type=EnumInfraTransportType.DATABASE,
            operation=operation,
            target_name=self._table,
        )

    async def load(
        self, correlation_id: str, *, tenant_id: str | None = None
    ) -> tuple[str, int] | None:
        """Load the current opaque payload + version for a correlation_id.

        A named ``tenant_id`` reads only that customer's (or an unrecorded) row.

        Returns:
            ``(payload_json, version)`` if a row exists, else ``None``.
        """
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    f"SELECT payload::text AS payload_json, version "  # noqa: S608 — table + key column validated in __init__
                    f"FROM {self._table} WHERE {self._key_column} = $1 "
                    f"AND ($2::text IS NULL OR tenant_id IN ($2, ''))",
                    correlation_id,
                    tenant_id,
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io load failed: {type(exc).__name__}",
                op_name="load",
                table=self._table,
                context=self._context("load", correlation_id),
            ) from exc
        return None if row is None else (row["payload_json"], row["version"])

    async def seed(
        self,
        correlation_id: str,
        *,
        tenant_id: str,
        state: str,
        in_flight: bool,
        payload_json: str,
        pending_emissions: list[dict[str, object]] | None = None,
        publish_attempts: int = 0,
    ) -> bool:
        """Insert the first row for a correlation_id (leg-1 creation).

        Uses ``INSERT ... ON CONFLICT (correlation_id) DO NOTHING RETURNING``
        so a losing racer against a concurrent leg-1 dispatch for the same
        correlation_id can tell it lost (no row returned) and reload +
        retry against the winner's row rather than silently dropping its own
        ``handle()`` output.

        ``pending_emissions`` / ``publish_attempts`` are the OMN-14403 §4.1
        in-row-outbox columns (migration 093): commit-with-intent persists a
        leg's intended emissions IN THE SAME INSERT that seeds the FSM state,
        so a crash/CAS-loss between commit and publish cannot lose the batch —
        the committed row is the publish source, not the in-memory return.

        Returns:
            True if this call's INSERT won (row created), False if a
            concurrent seed already created the row first (conflict — the
            caller must reload and retry).
        """
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    f"INSERT INTO {self._table} "  # noqa: S608 — table + key column validated in __init__
                    f"({self._key_column}, tenant_id, state, in_flight, payload, "
                    f"pending_emissions, publish_attempts) "
                    f"VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7) "
                    f"ON CONFLICT ({self._key_column}) DO NOTHING "
                    f"RETURNING {self._key_column}",
                    correlation_id,
                    tenant_id,
                    state,
                    in_flight,
                    payload_json,
                    None
                    if pending_emissions is None
                    else json.dumps(pending_emissions),
                    publish_attempts,
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io seed failed: {type(exc).__name__}",
                op_name="seed",
                table=self._table,
                context=self._context("seed", correlation_id),
            ) from exc
        return row is not None

    async def cas_update(
        self,
        correlation_id: str,
        *,
        tenant_id: str,
        state: str,
        in_flight: bool,
        payload_json: str,
        expected_version: int,
        pending_emissions: list[dict[str, object]] | None = None,
        publish_attempts: int | None = None,
    ) -> int:
        """Compare-and-swap update gated on the row's version and customer.

        ``pending_emissions`` is always written (``None`` clears it — the
        CAS'd finalize path, spec §4.1 step 3). ``publish_attempts`` is written
        only when supplied (``None`` leaves the existing counter unchanged, via
        ``COALESCE``) so a plain state advance does not reset the poison-retry
        counter.

        Returns:
            Row count affected by the UPDATE (0 = conflict — a concurrent
            writer advanced ``version``, or another customer's row).
        """
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                result = await conn.execute(
                    f"UPDATE {self._table} "  # noqa: S608 — table + key column validated in __init__
                    f"SET payload = $1::jsonb, state = $2, in_flight = $3, "
                    f"tenant_id = $4, pending_emissions = $5::jsonb, "
                    f"publish_attempts = COALESCE($6, publish_attempts), "
                    f"version = version + 1 "
                    f"WHERE {self._key_column} = $7 AND version = $8 "
                    f"AND tenant_id IN ($4, '')",
                    payload_json,
                    state,
                    in_flight,
                    tenant_id,
                    None
                    if pending_emissions is None
                    else json.dumps(pending_emissions),
                    publish_attempts,
                    correlation_id,
                    expected_version,
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io cas_update failed: {type(exc).__name__}",
                op_name="cas_update",
                table=self._table,
                context=self._context("cas_update", correlation_id),
            ) from exc
        # asyncpg execute() returns a tag string like "UPDATE 1" / "UPDATE 0".
        return int(result.split()[-1])

    async def select_recoverable_batches(self) -> list[dict[str, object]]:
        """Return in-flight rows carrying a non-empty ``pending_emissions`` batch.

        The P3b boot/redeploy recovery seam (spec §4.1 D2/E3): the ADAPTER
        surfaces the recoverable rows, the state_io WRAPPER (which owns the bus)
        re-publishes them with the same row-derived deterministic ids and
        CAS-finalizes. Selected REGARDLESS of TTL — a duplicate re-publish is
        benign (row-derived ids collapse at the consume-path dedupe), and gating
        the re-publish on TTL would strand a seconds-old crashed row's batch
        until it aged past the stale TTL.
        """
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT {self._key_column} AS correlation_id, "  # noqa: S608 — table + key column validated in __init__
                    f"tenant_id, state, in_flight, "
                    f"payload::text AS payload_json, version, "
                    f"pending_emissions::text AS pending_emissions_json, "
                    f"publish_attempts "
                    f"FROM {self._table} "
                    f"WHERE in_flight "
                    f"  AND pending_emissions IS NOT NULL "
                    f"  AND jsonb_array_length(pending_emissions) > 0",
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io select_recoverable_batches failed: {type(exc).__name__}",
                op_name="select_recoverable_batches",
                table=self._table,
                context=self._context("select_recoverable_batches", None),
            ) from exc
        recoverable: list[dict[str, object]] = []
        for row in rows:
            pending_json = row["pending_emissions_json"]
            recoverable.append(
                {
                    "correlation_id": row["correlation_id"],
                    "tenant_id": row["tenant_id"],
                    "state": row["state"],
                    "in_flight": row["in_flight"],
                    "payload_json": row["payload_json"],
                    "version": row["version"],
                    "pending_emissions": (
                        json.loads(pending_json) if pending_json else []
                    ),
                    "publish_attempts": row["publish_attempts"],
                }
            )
        return recoverable

    async def select_abandoned_rows(self, ttl_seconds: int) -> list[dict[str, object]]:
        """Return genuinely abandoned in-flight rows past their completion bound.

        The SELECT half of :meth:`recover_stale_rows`, split out so the caller
        that OWNS THE BUS can emit a real terminal event for each row before the
        row is closed (OMN-18296). The adapter still has no bus, and still must
        not: the layering that keeps it out of the publish path is the same one
        that made ``recover_stale_rows`` row-only in the first place. What
        changes is that giving up is no longer expressible as a silent UPDATE —
        the give-up now has to travel as an event, so the adapter's job is to
        say WHICH rows, not to declare them failed by itself.

        Predicate is byte-for-byte the one ``recover_stale_rows`` fails on:
        non-terminal, ``in_flight``, no live ``pending_emissions`` batch (those
        are RECOVERABLE and belong to ``select_recoverable_batches``), and
        ``updated_at`` older than the bound. A row still being advanced by a
        live leg pushes ``updated_at`` forward and is never selected.

        Args:
            ttl_seconds: The contract-declared completion bound, in seconds.

        Returns:
            One dict per abandoned row, carrying everything the caller needs to
            build and publish a terminal without re-reading: key, tenant, state,
            payload JSON and the CAS ``version`` to finalize against.
        """
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT {self._key_column} AS correlation_id, "  # noqa: S608 — table + key column validated in __init__
                    f"tenant_id, state, payload::text AS payload_json, version, "
                    f"updated_at "
                    f"FROM {self._table} "
                    f"WHERE state NOT IN ('COMPLETED', 'FAILED') "
                    f"  AND in_flight "
                    f"  AND (pending_emissions IS NULL "
                    f"       OR jsonb_array_length(pending_emissions) = 0) "
                    f"  AND updated_at < NOW() - make_interval(secs => $1)",
                    ttl_seconds,
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io select_abandoned_rows failed: {type(exc).__name__}",
                op_name="select_abandoned_rows",
                table=self._table,
                context=self._context("select_abandoned_rows", None),
            ) from exc
        # The selected column names are the keys the caller reads.
        return [dict(row) for row in rows]

    async def recover_stale_rows(self, ttl_seconds: int | None = None) -> int:
        """Fail closed on abandoned in-flight rows past their TTL.

        Marks any row that is still ``in_flight`` and NOT terminal
        (``COMPLETED``/``FAILED``) whose ``updated_at`` is older than the TTL
        as ``FAILED`` — recovery from a process crash / redeploy that left a
        row wedged mid-workflow with no further leg ever arriving to advance
        it. Documented limitation (OMN-14208 slice-1): this is row-only
        recovery — no terminal event is emitted to the bus, since this
        adapter has no bus access (the full event-sourced end-state that
        emits a terminal FAILED event is OMN-14107).

        Args:
            ttl_seconds: Override for testing. Defaults to
                ``DELEGATION_STALE_TTL_SECONDS`` env var, else 900s.

        Returns:
            Number of rows recovered.
        """
        ttl = (
            ttl_seconds
            if ttl_seconds is not None
            else int(os.environ.get(_STALE_TTL_ENV, _DEFAULT_STALE_TTL_SECONDS))
        )
        try:
            pool = await self._get_pool()
            async with pool.acquire() as conn:
                result = await conn.execute(
                    f"UPDATE {self._table} "  # noqa: S608 — table + key column validated in __init__
                    f"SET state = 'FAILED', "
                    f"    in_flight = FALSE, "
                    f"    payload = jsonb_set("
                    f"        payload, '{{failure_reason}}', "
                    f"        '\"stale_in_flight_recovery\"'"
                    f"    ), "
                    f"    version = version + 1 "
                    f"WHERE state NOT IN ('COMPLETED', 'FAILED') "
                    f"  AND in_flight "
                    # OMN-14403 §4.1/§4.2 R1: NEVER blind-FAIL a row that still
                    # carries a live outbox batch — that would permanently destroy
                    # the persisted pending_emissions (a crash becomes strictly
                    # WORSE than today). Those rows are RECOVERABLE:
                    # select_recoverable_batches surfaces them and the wrapper
                    # re-publishes + CAS-finalizes. The give-up FAIL is reserved
                    # for genuinely abandoned rows with no batch to re-emit.
                    f"  AND (pending_emissions IS NULL "
                    f"       OR jsonb_array_length(pending_emissions) = 0) "
                    f"  AND updated_at < NOW() - make_interval(secs => $1)",
                    ttl,
                )
        except asyncpg.PostgresError as exc:
            raise RepositoryExecutionError(
                f"state_io recover_stale_rows failed: {type(exc).__name__}",
                op_name="recover_stale_rows",
                table=self._table,
                context=self._context("recover_stale_rows", None),
            ) from exc
        recovered = int(result.split()[-1])
        if recovered:
            logger.warning(
                "state_io recovered %d stale in-flight row(s) in %s "
                "(ttl_seconds=%d) — row-only recovery, no terminal event "
                "emitted (OMN-14107 tracks full event-sourced recovery)",
                recovered,
                self._table,
                ttl,
            )
        return recovered


class StateIoUnconfiguredError(RuntimeHostError):
    """Raised at wiring time when a contract declares state_io but its DSN env var is unset.

    State IO is a REQUIRED durability seam: a contract that opts in without a
    working DSN is a startup-fatal configuration error, not a degradable
    condition. Projection db_io topology bindings use the same fail-closed
    wiring-time configuration rule.
    """


__all__ = [
    "CONTEXTVAR_STATE_IO_ROWS",
    "StateIoUnconfiguredError",
    "StateStoreAdapter",
]

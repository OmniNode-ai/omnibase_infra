# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

# Copyright (c) 2026 OmniNode Team
"""Handler for validation ledger append operations with idempotent write support.

Mirrors ``HandlerLedgerAppend`` (node_ledger_write_effect) for the
validation_event_ledger table (OMN-14524). This handler composes with
HandlerDb for PostgreSQL operations, providing a typed interface for
appending cross-repo validation events to the ledger with duplicate
detection via ON CONFLICT DO NOTHING.

Bytes Encoding:
    ModelPayloadValidationLedgerAppend carries a base64-encoded
    ``envelope_bytes`` field since raw bytes cannot safely cross intent
    boundaries. This handler decodes it to bytes before passing to
    PostgreSQL, which stores it as BYTEA.

Idempotency:
    Uses INSERT ... ON CONFLICT DO NOTHING RETURNING with no named conflict
    target, so it works with either unique key (migrations 045 and 119). The
    same position with the same bytes is a duplicate, not an error. The same
    position with other bytes (a broker that lost its log) cannot be stored
    while the position key is in force, so append() raises (OMN-28425).

Design Decision - Composition with HandlerDb:
    This handler delegates SQL execution to HandlerDb rather than using
    asyncpg directly, matching HandlerLedgerAppend's design: circuit breaker
    protection, error classification, connection pool management, and
    consistent error handling.

Design Decision - Internally-Composed HandlerDb (mirrors OMN-14140):
    HandlerDb is composed INTERNALLY from `container` rather than accepted
    as a constructor argument. The contract-driven auto-wiring resolver AND
    the OMN-14516 intent-routing derivation both construct effect handlers
    as ``handler_cls(container, dsn)`` -- a two-arg constructor accepting an
    arbitrary ``db_handler: HandlerDb`` parameter cannot be resolved by
    either path. This is precisely why ``PostgresValidationLedgerRepository``
    (which requires a pre-built ``asyncpg.Pool``) could never be wired: it
    has no ``(container, dsn)`` constructor shape.

    The auto-wiring resolver never calls `initialize()` on constructed
    handlers, so the composed HandlerDb connects lazily on first real use via
    `_ensure_db_ready()` rather than requiring an external initialize() call.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from omnibase_core.models.dispatch import ModelHandlerOutput
from omnibase_infra.enums import (
    EnumHandlerType,
    EnumHandlerTypeCategory,
    EnumInfraTransportType,
)
from omnibase_infra.errors import ModelInfraErrorContext, RuntimeHostError
from omnibase_infra.models.validation_ledger import (
    ModelPayloadValidationLedgerAppend,
    ModelValidationLedgerAppendResult,
)
from omnibase_infra.nodes.node_validation_ledger_write_effect.container.container_handler_db import (
    bind_handler_db,
)
from omnibase_infra.runtime.dispatch_envelope_context import current_dispatch_envelope

if TYPE_CHECKING:
    from omnibase_core.container import ModelONEXContainer

logger = logging.getLogger(__name__)

# Handler ID for ModelHandlerOutput
HANDLER_ID_VALIDATION_LEDGER_APPEND: str = "validation-ledger-append-handler"

# SQL for idempotent append with duplicate detection. Mirrors
# PostgresValidationLedgerRepository._SQL_APPEND -- same table, same columns,
# same ON CONFLICT clause -- this handler is a constructable alternate write
# surface for the same validation_event_ledger table, not a schema change.
_SQL_APPEND = """
INSERT INTO validation_event_ledger (
    run_id,
    repo_id,
    event_type,
    event_version,
    occurred_at,
    kafka_topic,
    kafka_partition,
    kafka_offset,
    envelope_bytes,
    envelope_hash
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
ON CONFLICT DO NOTHING
RETURNING id
"""

# Run only after an append wrote nothing. One row when the position is held by
# other bytes; none when this event is already stored.
_SQL_POSITION_HELD_BY_ANOTHER = """
SELECT 1 AS held_by_another
FROM validation_event_ledger
WHERE kafka_topic = $1 AND kafka_partition = $2 AND kafka_offset = $3
HAVING NOT bool_or(envelope_hash = $4)
"""


class HandlerValidationLedgerAppend:
    """Handler for appending validation events to the validation ledger.

    The append operation for validation_event_ledger persistence, composing
    with HandlerDb for PostgreSQL operations. Mirrors HandlerLedgerAppend's
    shape exactly so the kernel's generic intent-routing derivation
    (OMN-14516) can construct it as ``HandlerValidationLedgerAppend(container,
    dsn)`` with no by-name allowlist entry.

    Attributes:
        handler_type: EnumHandlerType.INFRA_HANDLER
        handler_category: EnumHandlerTypeCategory.EFFECT

    Example:
        >>> handler = HandlerValidationLedgerAppend(container)
        >>> await handler.initialize({})
        >>> result = await handler.append(payload)
        >>> if result.duplicate:
        ...     logger.info("Validation event already in ledger")
    """

    def __init__(
        self,
        container: ModelONEXContainer,
        db_dsn: str | None = None,
    ) -> None:
        """Initialize the validation ledger append handler.

        Args:
            container: ONEX dependency injection container. HandlerDb is
                composed internally from this container so the auto-wiring
                resolver and intent-routing derivation can construct this
                handler with a single, always-resolvable constructor shape.
            db_dsn: Optional PostgreSQL DSN supplied by the runtime auto-wiring
                boundary. Handlers do not read environment directly; runtime
                composition owns that IO boundary.
        """
        self._container = container
        self._db_handler = bind_handler_db(container)
        self._db_dsn = db_dsn.strip() if db_dsn else ""
        self._initialized: bool = False
        self._db_init_lock = asyncio.Lock()

    @property
    def handler_type(self) -> EnumHandlerType:
        """Return the architectural role of this handler."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """Return the behavioral classification of this handler."""
        return EnumHandlerTypeCategory.EFFECT

    async def initialize(self, config: dict[str, object]) -> None:
        """Initialize the handler by connecting its composed HandlerDb.

        The contract-driven auto-wiring resolver never calls initialize() on
        constructed handlers, so this is an optional eager-connect path for
        callers that do invoke it explicitly (tests, hand-wired call sites).
        append() connects lazily via `_ensure_db_ready()` regardless.

        Args:
            config: Optional configuration dict. A non-empty ``dsn`` value
                updates the runtime-supplied DSN before connecting.

        Raises:
            RuntimeHostError: If no PostgreSQL DSN is configured.
        """
        config_dsn = config.get("dsn")
        if isinstance(config_dsn, str) and config_dsn.strip():
            self._db_dsn = config_dsn.strip()
        await self._ensure_db_ready()
        logger.info(
            "%s initialized successfully",
            self.__class__.__name__,
            extra={"handler": self.__class__.__name__},
        )

    async def shutdown(self) -> None:
        """Shutdown the handler and its internally-composed HandlerDb."""
        if self._initialized:
            await self._db_handler.shutdown()
        self._initialized = False
        logger.info("HandlerValidationLedgerAppend shutdown complete")

    async def _ensure_db_ready(self) -> None:
        """Lazily connect the composed HandlerDb on first real use.

        The auto-wiring resolver constructs contract-routed handlers from
        `container` alone and never calls their `initialize()` method, so
        this handler owns its HandlerDb connection lifecycle instead of
        relying on an external initialize() call. Guarded by a lock so
        concurrent first-dispatches connect exactly once.

        Raises:
            RuntimeHostError: If no PostgreSQL DSN was supplied by runtime
                composition or initialize({"dsn": ...}).
        """
        if self._initialized:
            return
        async with self._db_init_lock:
            if self._initialized:
                return
            dsn = self._db_dsn
            if not dsn:
                ctx = ModelInfraErrorContext.with_correlation(
                    transport_type=EnumInfraTransportType.DATABASE,
                    operation="validation_ledger.append.connect",
                )
                raise RuntimeHostError(
                    "Missing PostgreSQL DSN for validation ledger persistence -- "
                    "provide db_dsn at construction or initialize({'dsn': ...})",
                    context=ctx,
                )
            await self._db_handler.initialize({"dsn": dsn})
            self._initialized = True

    async def append(
        self,
        payload: ModelPayloadValidationLedgerAppend,
    ) -> ModelValidationLedgerAppendResult:
        """Append a validation event to the validation ledger.

        Decodes base64 envelope bytes, executes idempotent INSERT, and
        detects duplicates via the RETURNING clause.

        Args:
            payload: Validation event payload containing Kafka position and
                envelope data.

        Returns:
            ModelValidationLedgerAppendResult with success, ledger_entry_id,
            and duplicate flag.

        Raises:
            RuntimeHostError: If no PostgreSQL DSN is configured, or
                validation fails.
            InfraConnectionError: If database connection fails.
            InfraTimeoutError: If operation times out.
        """
        # Lazily connect the composed HandlerDb on first real use.
        await self._ensure_db_ready()

        envelope_bytes = self._decode_base64(payload.envelope_bytes)

        # Build parameters for INSERT. Order must match $1..$10 in _SQL_APPEND.
        parameters: list[object] = [
            payload.run_id,  # $1
            payload.repo_id,  # $2
            payload.event_type,  # $3
            payload.event_version,  # $4
            payload.occurred_at,  # $5
            payload.kafka_topic,  # $6
            payload.kafka_partition,  # $7
            payload.kafka_offset,  # $8
            envelope_bytes,  # $9 (BYTEA)
            payload.envelope_hash,  # $10
        ]

        envelope: dict[str, object] = {
            "operation": "db.query",  # Use query because RETURNING produces rows
            "payload": {
                "sql": _SQL_APPEND,
                "parameters": parameters,
            },
            "correlation_id": str(payload.correlation_id or uuid4()),
        }

        logger.debug(
            "Appending validation event to ledger",
            extra={
                "kafka_topic": payload.kafka_topic,
                "kafka_partition": payload.kafka_partition,
                "kafka_offset": payload.kafka_offset,
                "run_id": str(payload.run_id),
            },
        )

        # Execute via HandlerDb
        db_result = await self._db_handler.execute(envelope)

        if db_result.result is None:
            ctx = ModelInfraErrorContext.with_correlation(
                correlation_id=payload.correlation_id,
                transport_type=EnumInfraTransportType.DATABASE,
                operation="validation_ledger.append",
            )
            raise RuntimeHostError("Database operation returned no result", context=ctx)

        rows = db_result.result.payload.rows
        if rows and len(rows) > 0:
            ledger_entry_id = UUID(str(rows[0]["id"]))
            duplicate = False
            logger.debug(
                "Validation event appended to ledger",
                extra={
                    "ledger_entry_id": str(ledger_entry_id),
                    "kafka_topic": payload.kafka_topic,
                    "kafka_partition": payload.kafka_partition,
                    "kafka_offset": payload.kafka_offset,
                },
            )
        else:
            held = await self._db_handler.execute(
                {
                    "operation": "db.query",
                    "payload": {
                        "sql": _SQL_POSITION_HELD_BY_ANOTHER,
                        "parameters": [
                            payload.kafka_topic,
                            payload.kafka_partition,
                            payload.kafka_offset,
                            payload.envelope_hash,
                        ],
                    },
                    "correlation_id": str(payload.correlation_id or uuid4()),
                }
            )
            if held.result is not None and held.result.payload.rows:
                raise RuntimeHostError(
                    "Validation event not stored: another record holds its broker "
                    f"position (topic={payload.kafka_topic} "
                    f"partition={payload.kafka_partition} "
                    f"offset={payload.kafka_offset}); the broker lost its log and "
                    "issues offsets again",
                    context=ModelInfraErrorContext.with_correlation(
                        correlation_id=payload.correlation_id,
                        transport_type=EnumInfraTransportType.DATABASE,
                        operation="validation_ledger.append",
                    ),
                )
            ledger_entry_id = None
            duplicate = True
            logger.debug(
                "Duplicate validation event detected (already in ledger)",
                extra={
                    "kafka_topic": payload.kafka_topic,
                    "kafka_partition": payload.kafka_partition,
                    "kafka_offset": payload.kafka_offset,
                },
            )

        return ModelValidationLedgerAppendResult(
            success=True,
            ledger_entry_id=ledger_entry_id,
            duplicate=duplicate,
            kafka_topic=payload.kafka_topic,
            kafka_partition=payload.kafka_partition,
            kafka_offset=payload.kafka_offset,
        )

    def _decode_base64(self, encoded: str) -> bytes:
        """Decode base64 string to bytes.

        Args:
            encoded: Base64-encoded string.

        Returns:
            Decoded bytes.

        Raises:
            RuntimeHostError: If decoding fails.
        """
        try:
            return base64.b64decode(encoded, validate=True)
        except binascii.Error as e:
            ctx = ModelInfraErrorContext.with_correlation(
                transport_type=EnumInfraTransportType.DATABASE,
                operation="validation_ledger.append",
            )
            raise RuntimeHostError(
                f"Failed to decode base64 envelope bytes: {type(e).__name__}",
                context=ctx,
            ) from e

    async def handle(
        self,
        request: ModelPayloadValidationLedgerAppend,
    ) -> ModelHandlerOutput[ModelValidationLedgerAppendResult]:
        """Append the typed payload delivered by the runtime and wrap the result.

        Args:
            request: Validation event payload containing Kafka position,
                envelope data, and an optional correlation ID for tracing.

        Returns:
            ModelHandlerOutput wrapping ModelValidationLedgerAppendResult.
        """
        payload = request
        envelope = current_dispatch_envelope()
        correlation_id = (
            (envelope.correlation_id if envelope is not None else None)
            or payload.correlation_id
            or uuid4()
        )
        input_envelope_id = envelope.envelope_id if envelope is not None else uuid4()
        if payload.correlation_id != correlation_id:
            # Keep the DB operation and handler output on the same trace without
            # mutating the frozen request supplied by the dispatch adapter.
            payload = payload.model_copy(update={"correlation_id": correlation_id})

        result = await self.append(payload)

        return ModelHandlerOutput.for_compute(
            input_envelope_id=input_envelope_id,
            correlation_id=correlation_id,
            handler_id=HANDLER_ID_VALIDATION_LEDGER_APPEND,
            result=result,
        )

    async def execute(
        self,
        envelope: dict[str, object],
    ) -> ModelHandlerOutput[ModelValidationLedgerAppendResult]:
        """Execute validation ledger append from envelope (ProtocolHandler interface).

        The standard handler interface for contract-driven invocation. It
        extracts the payload from the envelope and delegates to the append()
        method.

        Args:
            envelope: Request envelope containing:
                - operation: "validation_ledger.append"
                - payload: ModelPayloadValidationLedgerAppend as dict
                - correlation_id: Optional correlation ID

        Returns:
            ModelHandlerOutput wrapping ModelValidationLedgerAppendResult.
        """
        from omnibase_infra.models.validation_ledger import (
            ModelPayloadValidationLedgerAppend,
        )

        correlation_id_raw = envelope.get("correlation_id")
        correlation_id = (
            UUID(str(correlation_id_raw)) if correlation_id_raw else uuid4()
        )
        input_envelope_id = uuid4()

        payload_raw = envelope.get("payload")
        if not isinstance(payload_raw, dict):
            ctx = ModelInfraErrorContext.with_correlation(
                correlation_id=correlation_id,
                transport_type=EnumInfraTransportType.DATABASE,
                operation="validation_ledger.append",
            )
            raise RuntimeHostError(
                "Missing or invalid 'payload' in envelope",
                context=ctx,
            )

        payload = ModelPayloadValidationLedgerAppend.model_validate(payload_raw)

        result = await self.append(payload)

        return ModelHandlerOutput.for_compute(
            input_envelope_id=input_envelope_id,
            correlation_id=correlation_id,
            handler_id=HANDLER_ID_VALIDATION_LEDGER_APPEND,
            result=result,
        )


__all__ = ["HandlerValidationLedgerAppend"]

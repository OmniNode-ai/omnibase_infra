# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The in-flight bound a contract's consumers run under, store first (OMN-25856).

An operating limit is a setting: it changes in the settings store, not by a pull
request. The record is the overlay ``runtime_consume_concurrency``, one entry per
contract name in the shape of the contract key
(``{"max_in_flight_records": <bound>}``). With no store declared, no record, or no
entry for the contract, the bound is what it was before: the contract's
``consume_concurrency`` declaration, else one record at a time. A declared store
that cannot be built or read, and a record that cannot be validated, raise
``ConsumeConcurrencyStoreError``: the contract attaches no consumer on a guessed
bound.

The store is the one the ``ONEX_SETTINGS_STORE_*`` inputs name, and its kinds are
the ``store_*`` plugins registered under ``onex.backends`` by the distribution
that carries them; infra imports none. A process that names its store only in a
bootstrap file is not read here.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import cast
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from omnibase_core.types import JsonType
from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models.event_bus.model_consume_bound_request import (
    ModelConsumeBoundRequest,
)
from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
    ModelConsumeConcurrency,
    load_consume_concurrency,
)
from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
    ModelDiscoveredContract,
)
from omnibase_spi.protocols.storage import ProtocolOverlayStore

__all__ = [
    "CONSUME_CONCURRENCY_OVERLAY_ID",
    "ConsumeConcurrencyStoreError",
    "HandlerConsumeBound",
    "read_stored_consume_concurrency",
]

CONSUME_CONCURRENCY_OVERLAY_ID = "runtime_consume_concurrency"
_STORE_KIND_INPUT = "ONEX_SETTINGS_STORE_KIND"
_STORE_BACKENDS_GROUP = "onex.backends"
_STORE_KIND_PREFIX = "store_"

_StoreKey = tuple[tuple[str, str], ...]
_StoreRecord = Mapping[str, JsonType] | None
_StoreBuilder = Callable[[Mapping[str, str], Mapping[str, str]], ProtocolOverlayStore]

# Per event loop: a store may hold a connection pool, which belongs to the loop
# that opened it. Contracts attach concurrently and share the read in flight, so
# one burst opens one pool and waits for an unanswering store once. A finished
# read is not kept, so a later attach sees the current record.
_STORES: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_StoreKey, ProtocolOverlayStore]
] = WeakKeyDictionary()
_STORE_READS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_StoreKey, asyncio.Task[_StoreRecord]]
] = WeakKeyDictionary()


class ConsumeConcurrencyStoreError(ProtocolConfigurationError):
    """The declared settings store gave no usable answer for a consume bound.

    The message names the bootstrap input, the overlay or the contract. It never
    carries the value of an input, nor the text of the backend's own exception
    (OMN-25856).
    """


def _store_input(environ: Mapping[str, str], name: str) -> str:
    value = environ.get(name, "").strip()
    if not value:
        raise ConsumeConcurrencyStoreError(
            f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store input {name} "
            "is missing, so no in-flight bound can be read"
        )
    return value


def _declared_store(
    environ: Mapping[str, str], loop: asyncio.AbstractEventLoop
) -> tuple[_StoreKey, ProtocolOverlayStore]:
    """The store the inputs name, and the key this loop holds it under."""
    kind = _store_input(environ, _STORE_KIND_INPUT)
    points = (
        tuple(entry_points(group=_STORE_BACKENDS_GROUP, name=kind))
        if kind.startswith(_STORE_KIND_PREFIX)
        else ()
    )
    if not points:
        raise ConsumeConcurrencyStoreError(
            f"{_STORE_KIND_INPUT} names the kind {kind}, which no installed "
            f"{_STORE_BACKENDS_GROUP} store backend registers"
        )
    try:
        backend = points[0].load()()
        input_names: tuple[str, ...] = tuple(backend.spec.inputs)
        secret_names: tuple[str, ...] = tuple(backend.spec.secrets)
        build = cast("_StoreBuilder", backend.build)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        raise ConsumeConcurrencyStoreError(
            f"the settings store backend {kind} did not load ({type(exc).__name__})"
        ) from None
    inputs = {name: _store_input(environ, name) for name in input_names}
    secrets = {name: _store_input(environ, name) for name in secret_names}
    key: _StoreKey = (
        (_STORE_KIND_INPUT, kind),
        *inputs.items(),
        *secrets.items(),
    )
    stores = _STORES.setdefault(loop, {})
    store = stores.get(key)
    if store is None:
        try:
            store = stores[key] = build(inputs, secrets)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            raise ConsumeConcurrencyStoreError(
                f"the settings store of kind {kind} could not be built "
                f"({type(exc).__name__})"
            ) from None
    return key, store


async def read_stored_consume_concurrency(
    contract_name: str, environ: Mapping[str, str]
) -> ModelConsumeConcurrency | None:
    """The settings store's bound for one contract, or None when it sets none.

    Args:
        contract_name: The contract's name, the key of its entry in the record.
        environ: The process's bootstrap inputs, which name the settings store.

    Returns:
        None when no store is declared, it holds no record, or the record names
        no such contract; else the stored bound.

    Raises:
        ConsumeConcurrencyStoreError: A store is declared and gave no usable
            answer.
    """
    if not environ.get(_STORE_KIND_INPUT, "").strip():
        return None
    loop = asyncio.get_running_loop()
    key, store = _declared_store(environ, loop)
    reads = _STORE_READS.setdefault(loop, {})
    read = reads.get(key)
    if read is None:
        read = loop.create_task(store.read_current(CONSUME_CONCURRENCY_OVERLAY_ID))
        reads[key] = read
        read.add_done_callback(lambda _: reads.pop(key, None))
    # ``wait`` leaves the shared read running if this caller is cancelled, and each
    # backend raises its own types, so the failure is read off the task.
    await asyncio.wait({read})
    failure = read.exception()
    if failure is not None:
        raise ConsumeConcurrencyStoreError(
            f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store did not answer "
            f"({type(failure).__name__})"
        )
    record = read.result()
    if record is None:
        return None
    document = record.get("document")
    if not isinstance(document, dict):
        raise ConsumeConcurrencyStoreError(
            f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store's record holds "
            "no document"
        )
    if contract_name not in document:
        return None
    entry = document[contract_name]
    refusal = (
        f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the entry for {contract_name} is not a "
        "valid max_in_flight_records bound"
    )
    # An entry without the field would validate to the model's default of one.
    if not isinstance(entry, dict) or "max_in_flight_records" not in entry:
        raise ConsumeConcurrencyStoreError(refusal)
    try:
        return ModelConsumeConcurrency.model_validate(entry)
    except ValidationError:
        raise ConsumeConcurrencyStoreError(refusal) from None


class HandlerConsumeBound:
    """Resolve one contract's consume bound: the store's entry, else the contract's."""

    def __init__(self, *, environ: Mapping[str, str]) -> None:
        """Take the bootstrap inputs that name the settings store."""
        self._environ = environ

    @property
    def handler_type(self) -> EnumHandlerType:
        """INFRA_HANDLER: decides how a node consumes."""
        return EnumHandlerType.INFRA_HANDLER

    @property
    def handler_category(self) -> EnumHandlerTypeCategory:
        """EFFECT: reads the settings store."""
        return EnumHandlerTypeCategory.EFFECT

    async def handle(
        self, request: ModelConsumeBoundRequest
    ) -> ModelConsumeConcurrency:
        """The bound for one contract.

        Raises:
            ConsumeConcurrencyStoreError: A store is declared and gave no usable
                answer.
            ValueError: The contract's own declaration is malformed.
        """
        declared = load_consume_concurrency(request.contract_path)
        stored = await read_stored_consume_concurrency(
            request.contract_name, self._environ
        )
        return declared if stored is None else stored

    @classmethod
    async def bound_for(
        cls, contract: ModelDiscoveredContract, environ: Mapping[str, str]
    ) -> ModelConsumeConcurrency:
        """The bound auto-wiring applies to a discovered contract."""
        return await cls(environ=environ).handle(
            ModelConsumeBoundRequest(
                contract_name=contract.name, contract_path=contract.contract_path
            )
        )

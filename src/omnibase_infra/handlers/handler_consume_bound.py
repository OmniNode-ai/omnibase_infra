# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The in-flight bound a contract's consumers run under, store first (OMN-25856).

An operating limit is a setting: it changes in the settings store, not by a pull
request. The record is the overlay ``runtime_consume_concurrency``, one entry per
contract name in the shape of the contract key
(``{"max_in_flight_records": <bound>}``). With no store declared, no record, or no
entry for the contract, the bound is what it was before: the contract's
``consume_concurrency`` declaration, else one record at a time.

The store never costs a contract its consumer (AC18). A store that cannot be
built, refuses the read or does not answer, and an entry that does not validate,
leave the last number this process read, else the contract's, and write one
``ConsumeConcurrencyStoreError`` log line. A silent store is waited for once, for
the runtime's declared database query wait; until it answers again, later attaches
read it without waiting.

The store is the one the ``ONEX_SETTINGS_STORE_*`` inputs name, and its kinds are
the ``store_*`` plugins registered under ``onex.backends`` by the distribution
that carries them; infra imports none. A process that names its store only in a
bootstrap file is not read here.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, cast
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from omnibase_core.types import JsonType
from omnibase_infra.enums import EnumHandlerType, EnumHandlerTypeCategory
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models.event_bus.model_consume_bound_request import (
    ModelConsumeBoundRequest,
)
from omnibase_infra.models.operational_timeouts import TIMEOUTS
from omnibase_spi.protocols.storage import ProtocolOverlayStore

if TYPE_CHECKING:
    # The auto-wiring package imports this module, so these load at call time: a
    # process without auto-wiring opens its settings store from here (OMN-19415).
    from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
        ModelConsumeConcurrency,
    )
    from omnibase_infra.runtime.auto_wiring.models.model_discovered_contract import (
        ModelDiscoveredContract,
    )

__all__ = [
    "CONSUME_CONCURRENCY_OVERLAY_ID",
    "ConsumeConcurrencyStoreError",
    "HandlerConsumeBound",
    "declares_no_settings_store",
    "open_declared_settings_store",
    "read_stored_consume_concurrency",
]

logger = logging.getLogger(__name__)

CONSUME_CONCURRENCY_OVERLAY_ID = "runtime_consume_concurrency"
_STORE_KIND_INPUT = "ONEX_SETTINGS_STORE_KIND"
# A profile that runs no settings store says so; a missing kind is not a statement.
_NO_STORE_INPUT = "ONEX_SETTINGS_STORE_ABSENT"
_NO_STORE_DECLARED = "true"
_STORE_BACKENDS_GROUP = "onex.backends"
_STORE_KIND_PREFIX = "store_"

_StoreKey = tuple[tuple[str, str], ...]
_StoreRecord = Mapping[str, JsonType] | None
_StoreBuilder = Callable[[Mapping[str, str], Mapping[str, str]], ProtocolOverlayStore]
_StoreOpener = Callable[[], ProtocolOverlayStore]


class ConsumeBoundStoreState:
    """What this process last learned from one store."""

    def __init__(self) -> None:
        self.bounds: dict[str, ModelConsumeConcurrency] = {}
        self.reported: set[str] = set()
        self.silent = False
        self.read: asyncio.Task[_StoreRecord] | None = None

    def report(self, message: str) -> None:
        """Write the named error an alarm reads, once until the store is sound."""
        if message not in self.reported:
            self.reported.add(message)
            logger.error("%s: %s", ConsumeConcurrencyStoreError.__name__, message)

    def absorb(self, read: asyncio.Task[_StoreRecord]) -> None:
        """Take one finished read into the last numbers read."""
        if self.read is read:
            self.read = None
        if read.cancelled():
            return
        self.silent = False
        failure = read.exception()
        if failure is not None:
            self.report(
                f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store did not "
                f"answer ({type(failure).__name__})"
            )
            return
        record = read.result()
        document = {} if record is None else record.get("document")
        if not isinstance(document, dict):
            self.report(
                f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store's record "
                "holds no document"
            )
            return
        bounds: dict[str, ModelConsumeConcurrency] = {}
        sound = True
        for name, entry in document.items():
            bound = _entry_bound(entry)
            if bound is None:
                sound = False
                self.report(
                    f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the entry for {name} is "
                    "not a valid max_in_flight_records bound"
                )
                bound = self.bounds.get(name)
            if bound is not None:
                bounds[name] = bound
        self.bounds = bounds
        if sound:
            self.reported.clear()


# Per event loop: a store may hold a connection pool, which belongs to the loop
# that opened it. Contracts attach concurrently and share the read in flight.
_STORES: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_StoreKey, ProtocolOverlayStore]
] = WeakKeyDictionary()
_STATES: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_StoreKey, ConsumeBoundStoreState]
] = WeakKeyDictionary()


def _entry_bound(entry: JsonType) -> ModelConsumeConcurrency | None:
    """One entry's bound, or None when the entry does not validate."""
    # An entry without the field would validate to the model's default of one.
    if not isinstance(entry, dict) or "max_in_flight_records" not in entry:
        return None
    from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
        ModelConsumeConcurrency,
    )

    try:
        return ModelConsumeConcurrency.model_validate(entry)
    except ValidationError:
        return None


class ConsumeConcurrencyStoreError(ProtocolConfigurationError):
    """The declared settings store gave no usable answer for a consume bound.

    Never raised out of the read: its name heads the error log line. The message
    names the bootstrap input, the overlay or the contract. It never carries the
    value of an input, nor the text of the backend's own exception (OMN-25856).
    """


def _store_input(
    environ: Mapping[str, str],
    name: str,
    overlay_id: str = CONSUME_CONCURRENCY_OVERLAY_ID,
) -> str:
    value = environ.get(name, "").strip()
    if not value:
        raise ConsumeConcurrencyStoreError(
            f"{overlay_id}: the settings store input {name} is missing, so the "
            "record cannot be read"
        )
    return value


def declares_no_settings_store(
    environ: Mapping[str, str], *, overlay_id: str = CONSUME_CONCURRENCY_OVERLAY_ID
) -> bool:
    """Whether the process's profile states that it has no settings store.

    Raises:
        ConsumeConcurrencyStoreError: The statement is not the one word it may be,
            or the process also names a store.
    """
    stated = environ.get(_NO_STORE_INPUT, "").strip()
    if not stated:
        return False
    if stated != _NO_STORE_DECLARED:
        raise ConsumeConcurrencyStoreError(
            f"{overlay_id}: {_NO_STORE_INPUT} is set to something other than "
            f"{_NO_STORE_DECLARED}"
        )
    if environ.get(_STORE_KIND_INPUT, "").strip():
        raise ConsumeConcurrencyStoreError(
            f"{overlay_id}: {_NO_STORE_INPUT} states that there is no settings "
            f"store, and {_STORE_KIND_INPUT} names one"
        )
    return True


def open_declared_settings_store(
    environ: Mapping[str, str],
    loop: asyncio.AbstractEventLoop,
    *,
    overlay_id: str = CONSUME_CONCURRENCY_OVERLAY_ID,
) -> tuple[_StoreKey, _StoreOpener]:
    """How to open the store the inputs name, and the key this loop holds it under."""
    kind = environ.get(_STORE_KIND_INPUT, "").strip()
    if not kind:
        raise ConsumeConcurrencyStoreError(
            f"{overlay_id}: this runtime names no settings store "
            f"({_STORE_KIND_INPUT}) and does not state that it has none "
            f"({_NO_STORE_INPUT})"
        )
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
    inputs = {n: _store_input(environ, n, overlay_id) for n in input_names}
    secrets = {n: _store_input(environ, n, overlay_id) for n in secret_names}
    key: _StoreKey = (
        (_STORE_KIND_INPUT, kind),
        *inputs.items(),
        *secrets.items(),
    )
    stores = _STORES.setdefault(loop, {})

    def _open() -> ProtocolOverlayStore:
        store = stores.get(key)
        if store is None:
            store = stores[key] = build(inputs, secrets)
        return store

    return key, _open


async def _read_record(open_store: _StoreOpener) -> _StoreRecord:
    """Build the store if need be and read the record, as one task.

    A refused login is each backend's own exception type, at the build or at the
    read, so both fail the task and ``ConsumeBoundStoreState.absorb`` names the failure.
    """
    return await open_store().read_current(CONSUME_CONCURRENCY_OVERLAY_ID)


async def read_stored_consume_concurrency(
    contract_name: str, environ: Mapping[str, str]
) -> ModelConsumeConcurrency | None:
    """The settings store's bound for one contract, or None when it gives none.

    Args:
        contract_name: The contract's name, the key of its entry in the record.
        environ: The process's bootstrap inputs, which name the settings store.

    Returns:
        The bound last read for the contract. None when no store is declared, or
        none was ever read for it, or the newest record sets none.
    """
    if not environ.get(_STORE_KIND_INPUT, "").strip():
        return None
    loop = asyncio.get_running_loop()
    states = _STATES.setdefault(loop, {})
    try:
        key, open_store = open_declared_settings_store(environ, loop)
    except ConsumeConcurrencyStoreError as exc:
        states.setdefault((), ConsumeBoundStoreState()).report(str(exc))
        return None
    state = states.setdefault(key, ConsumeBoundStoreState())
    read = state.read
    if read is None:
        read = state.read = loop.create_task(_read_record(open_store))
        read.add_done_callback(state.absorb)
    if not state.silent:
        # ``wait`` leaves the shared read running if this caller is cancelled.
        done, _ = await asyncio.wait({read}, timeout=TIMEOUTS.database_query_seconds)
        if not done:
            state.silent = True
            state.report(
                f"{CONSUME_CONCURRENCY_OVERLAY_ID}: the settings store did not "
                "answer (TimeoutError)"
            )
            state.read = None
            read.cancel()
    return state.bounds.get(contract_name)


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
            ValueError: The contract's own declaration is malformed.
        """
        from omnibase_infra.runtime.auto_wiring.models.model_consume_concurrency import (
            load_consume_concurrency,
        )

        declared = load_consume_concurrency(request.contract_path)
        stored = await read_stored_consume_concurrency(
            request.contract_key, self._environ
        )
        return declared if stored is None else stored

    @classmethod
    async def bound_for(
        cls, contract: ModelDiscoveredContract, environ: Mapping[str, str]
    ) -> ModelConsumeConcurrency:
        """The bound auto-wiring applies to a discovered contract."""
        return await cls(environ=environ).handle(
            ModelConsumeBoundRequest(
                contract_key=contract.name, contract_path=contract.contract_path
            )
        )

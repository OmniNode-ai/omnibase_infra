# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Handler of node_unwrap_loss_compute (OMN-28674)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import lru_cache, wraps
from typing import cast

from prometheus_client import Counter
from pydantic import AliasChoices, AliasPath, BaseModel

from omnibase_core.models.events.model_event_envelope import ModelEventEnvelope
from omnibase_infra.enums.enum_unwrap_loss_verdict import EnumUnwrapLossVerdict
from omnibase_infra.models.dispatch.model_materialized_dispatch import (
    ModelMaterializedDispatch,
)
from omnibase_infra.models.dispatch.model_unwrap_loss_compute_request import (
    ModelUnwrapLossComputeRequest,
)
from omnibase_infra.nodes.node_unwrap_loss_compute.handler import NodeUnwrapLossCompute


# Transport-envelope keys the runtime adds around the domain payload. When the
# dispatch engine materializes a ModelEventEnvelope to a dict it nests the domain
# fields under ``payload`` and carries routing metadata (``partition_key`` etc.)
# alongside, so a mapping that carries a ``payload`` mapping plus any marker MAY
# be a transport envelope to unwrap. Mirrors omnimarket's
# ``_ENVELOPE_MARKER_KEYS`` predicate (OMN-12935/12936); the auto-wiring kernel
# unwraps here because it constructs the typed model itself, upstream of the
# handler's own coercion (OMN-12940).
#
# OMN-16050 — this marker set is a NECESSARY, NOT SUFFICIENT signal. The earlier
# text here asserted "domain models never declare these keys"; that invariant is
# FALSE. ``ModelEmitRequest`` (node_event_emit_effect) declares ``payload`` plus
# four of these markers (``event_type``, ``correlation_id``, ``partition_key``,
# ``event_id``), is structurally indistinguishable from a transport envelope, and
# was therefore unwrapped THROUGH — the handler got the caller's inner payload,
# ``model_validate`` raised, and every command DLQ'd. The registered-input-model
# stop condition below (``_is_registered_input_payload``) is what makes the
# heuristic safe: structure alone can never decide this.
_ENVELOPE_MARKER_KEYS: frozenset[str] = frozenset(
    {
        "partition_key",
        "event_type",
        "envelope_id",
        "event_id",
        "correlation_id",
        "__debug_trace",
    }
)


def _validation_alias_wire_keys(alias: object) -> set[str]:
    """Top-level wire keys a pydantic ``validation_alias`` can consume.

    ``validation_alias`` has three shapes and only the plain-string one is a
    single key. ``AliasPath("meta", "id")`` consumes the TOP-LEVEL key ``meta``
    (the remaining segments index inside that value), and ``AliasChoices`` holds
    a list of alternatives, each itself a string or an ``AliasPath``.

    Missing the non-string shapes is fail-OPEN for OMN-16050: a model aliased
    that way would fail ``_is_registered_input_payload``'s key-containment check
    even when the candidate IS the registered model, the unwrap would continue
    into the caller's payload, and the DLQ defect would return for exactly the
    contracts that use richer aliases.
    """
    if isinstance(alias, str):
        return {alias}
    if isinstance(alias, AliasPath):
        first = alias.path[0] if alias.path else None
        return {first} if isinstance(first, str) else set()
    if isinstance(alias, AliasChoices):
        keys: set[str] = set()
        for choice in alias.choices:
            keys |= _validation_alias_wire_keys(choice)
        return keys
    return set()


@lru_cache(maxsize=512)
def _model_declared_wire_keys(model: type[BaseModel]) -> frozenset[str]:
    """Every wire key ``model`` can accept: field names plus their input aliases."""
    keys: set[str] = set()
    for field_name, model_field in model.model_fields.items():
        keys.add(field_name)
        if isinstance(model_field.alias, str):
            keys.add(model_field.alias)
        keys |= _validation_alias_wire_keys(model_field.validation_alias)
    return frozenset(keys)


# What follows counts, per delivery, what unwrapping drops (OMN-28674). It only
# observes: nothing here changes, delays or refuses a message.

logger = logging.getLogger(__name__)

# The one state a delivery counts under is the first of these that occurred.
_STATE_ORDER: tuple[str, ...] = (
    "domain_field_lost",
    "unknown_field_lost",
    "not_judged",
    "nothing_lost",
    "no_level_peeled",
    "handler_without_watched_extraction",
    "no_handler_reached",
)
_LOSS_STATES = frozenset(_STATE_ORDER[:2])

_Judged = tuple[str, frozenset[str], int]


class _DeliveryNote:
    """What one delivery has shown so far, shared by every task it starts."""

    def __init__(self) -> None:
        self.reached = False
        self.attempts: dict[object, _Judged] = {}


_DELIVERY: ContextVar[_DeliveryNote | None] = ContextVar(
    "unwrap_loss_delivery", default=None
)


class UnwrapLossDeliveryCounter:
    """Deliveries by consumer group, subscribed topic and state."""

    def __init__(self) -> None:
        self._deliveries = Counter(
            "onex_dispatch_unwrap_deliveries_total",
            "Deliveries by what unwrapping drops; observation only.",
            ["consumer_group", "topic", "state"],
        )

    def record_delivery(
        self,
        *,
        consumer_group: str,
        topic: str,
        state: str,
        declared_keys: frozenset[str],
        unknown_key_count: int,
    ) -> None:
        """Add one delivery. Only names a schema declares are ever written."""
        self._deliveries.labels(
            consumer_group=consumer_group, topic=topic, state=state
        ).inc()
        if state in _LOSS_STATES:
            logger.info(
                "unwrap_loss state=%s topic=%s consumer_group=%s "
                "declared_keys=%s unknown_keys=%d",
                state,
                topic,
                consumer_group,
                ",".join(sorted(declared_keys)),
                unknown_key_count,
            )


@lru_cache(maxsize=1)
def process_unwrap_loss_counter() -> UnwrapLossDeliveryCounter:
    """The one counter of this process."""
    return UnwrapLossDeliveryCounter()


def _first_state(states: set[str]) -> str:
    return next(state for state in _STATE_ORDER if state in states)


def _judge_attempt(
    envelope: object, result: object, target_model: type[BaseModel] | None
) -> _Judged:
    """Judge every level the extraction peeled from ``envelope`` to ``result``."""
    states: set[str] = set()
    declared: set[str] = set()
    unknown = 0
    walked = False
    with suppress(Exception):  # an observer failure never reaches the message
        candidate = envelope
        if not isinstance(candidate, Mapping):
            candidate = getattr(candidate, "payload", candidate)
        while candidate is not result:
            level_keys = cast("Mapping[str, object]", candidate)
            inner = level_keys["payload"]
            judged = False
            with suppress(Exception):  # one level failing keeps the others
                request = ModelUnwrapLossComputeRequest(
                    outer_keys=frozenset(level_keys) - {"payload"},
                    inner_keys=frozenset(cast("Mapping[str, object]", inner)),
                    envelope_field_names=frozenset(ModelEventEnvelope.model_fields),
                    wrapper_keys=frozenset(
                        field.alias
                        for field in ModelMaterializedDispatch.model_fields.values()
                        if field.alias
                    ),
                    marker_keys=_ENVELOPE_MARKER_KEYS,
                    registered_wire_keys=None
                    if target_model is None
                    else _model_declared_wire_keys(target_model),
                )
                level = NodeUnwrapLossCompute().handle(request).judge_level
                states.add(level.verdict.value)
                declared |= level.transport_keys | level.domain_keys_lost
                unknown += len(level.unknown_keys)
                judged = True
            if not judged:
                states.add("not_judged")
                logger.warning("unwrap_loss level not judged")
            candidate = inner
        walked = True
    if not walked:
        states.add("not_judged")
        logger.warning("unwrap_loss walk not judged")
    return (
        _first_state(states or {"no_level_peeled"}),
        frozenset(declared),
        unknown,
    )


def note_unwrap(
    attempt: object,
    envelope: object,
    result: object,
    target_model: type[BaseModel] | None,
) -> None:
    """Note what one dispatcher's extraction dropped; its first one counts."""
    note = _DELIVERY.get()
    if note is None or attempt in note.attempts:
        return
    note.attempts[attempt] = _judge_attempt(envelope, result, target_model)


@contextmanager
def dispatcher_reached() -> Iterator[None]:
    """Mark that this delivery reached a dispatcher."""
    note = _DELIVERY.get()
    if note is not None:
        note.reached = True
    yield


def _write(
    note: _DeliveryNote,
    topic: str,
    consumer_group: str | None,
    counter: Callable[[], UnwrapLossDeliveryCounter],
) -> None:
    written = False
    with suppress(Exception):  # a failed count never reaches the message
        judged = list(note.attempts.values())
        states = {state for state, _, _ in judged}
        states.add(
            "handler_without_watched_extraction"
            if note.reached
            else "no_handler_reached"
        )
        counter().record_delivery(
            consumer_group=consumer_group or "group unknown",
            topic=topic or "topic unavailable",
            state=_first_state(states),
            declared_keys=frozenset().union(*(keys for _, keys, _ in judged)),
            unknown_key_count=max((count for _, _, count in judged), default=0),
        )
        written = True
    if not written:
        logger.warning("unwrap_loss delivery not counted")


def count_unwrap_loss(
    callback: Callable[[object], Awaitable[None]],
    topic: str,
    consumer_group: str | None,
    counter: Callable[[], UnwrapLossDeliveryCounter],
) -> Callable[[object], Awaitable[None]]:
    """Write exactly one count per delivery when ``callback`` leaves."""

    @wraps(callback)
    async def counted(message: object) -> None:
        note = _DeliveryNote()
        token = _DELIVERY.set(note)
        try:
            await callback(message)
        finally:
            _DELIVERY.reset(token)
            _write(note, topic, consumer_group, counter)

    return counted

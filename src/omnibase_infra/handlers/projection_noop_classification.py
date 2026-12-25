# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Did a projection handler attest that its zero-row return was designed? (OMN-26410)

The projection dispatch callback logs ERROR when a handler returns zero rows and
no terminal is owed, because that is how a lost write looks. A handler that has
nothing to write on purpose (the runtime tick of a writer that republishes a
snapshot once per interval, an event outside the projection's scope) returned
the same ``rows_upserted: 0``, so every such delivery read as a failed write: the
EvalResults writer logged the ERROR about once a second on the dev runtime.

This is a closed allowlist, in the direction ``projection_failure_classification``
and the ordering-guard count already take: only a result that positively carries
a known reason, for a delivery that reason can apply to, is an expected no-op.
Anything else -- no key, an unknown or mistyped value, a tick attestation on a
source topic -- is not attested and keeps the ERROR.

The key is optional by construction, as ``ROWS_REFUSED_KEY`` is: a handler that
omits it is read exactly as before, so a writer in ``omnimarket`` may send it
before or after this lands. The writer restates the key and the two values
rather than importing them.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Final

from omnibase_infra.enums.enum_projection_noop_reason import EnumProjectionNoopReason
from omnibase_infra.runtime.health.projection_apply_flow import (
    describe_projection_apply_divergence,
)
from omnibase_infra.topics.platform_topic_suffixes import SUFFIX_RUNTIME_TICK

if TYPE_CHECKING:
    from omnibase_infra.models.health.model_projection_apply_flow_verdict import (
        ModelProjectionApplyFlowVerdict,
    )

#: OMN-18992. The optional field a projection handler uses to say "I wrote
#: nothing ON PURPOSE, and here is how many rows an ordering guard refused".
#: Optional by construction: a handler omitting it is read exactly as it is
#: today, which is what makes this consumer-first across the repo boundary.
ROWS_REFUSED_KEY: Final[str] = "rows_refused_by_ordering_guard"


#: The result key a handler uses to attest why it wrote zero rows on purpose.
NOOP_REASON_KEY: Final[str] = "projection_noop_reason"


def read_attested_noop_reason(
    result: object, *, topic: str | None
) -> EnumProjectionNoopReason | None:
    """The reason a handler attested for a zero-row return, or ``None`` if it did not.

    ``None`` keeps the zero-row ERROR. A value that is not exactly one of the
    enum's wire strings is not attested: no case folding, no trimming, no
    coercion of a non-string.
    """
    if not isinstance(result, dict):
        return None
    raw = result.get(NOOP_REASON_KEY)
    if type(raw) is not str:
        return None
    try:
        reason = EnumProjectionNoopReason(raw)
    except ValueError:
        return None
    if reason is EnumProjectionNoopReason.TICK and topic != SUFFIX_RUNTIME_TICK:
        return None
    return reason


#: OMN-18910. The optional field a projection writer uses to report its
#: CUMULATIVE count of deltas it discarded since process start. A gauge, not a
#: per-call delta, because the graded fact is whether it RISES across windows:
#: one discard is legitimate idempotence and a high flat count is a measured
#: steady state, so a per-call increment could not tell those from loss.
#:
#: Optional on exactly the terms ``ROWS_REFUSED_KEY`` is, and for the same
#: reason: a writer that omits it behaves precisely as it does today, which is
#: what makes this consumer-first across the repository boundary. The producer
#: half is an ``omnimarket`` change and is NOT in this ticket.
#:
#: This is NOT the projection-api's snapshot-cache drop counter. That gauge
#: lives in a different container, is unreachable from this process, and is
#: already graded where it belongs -- the serving cache reads itself stale on a
#: drop streak, landed under OMN-18905 / omnimarket#2728. Do not add a second
#: reading of it here.
DELTAS_DROPPED_TOTAL_KEY: Final[str] = "deltas_dropped_total"


def _extract_deltas_dropped_total(result: object) -> int | None:
    """The writer's cumulative discarded-delta gauge, or ``None`` if unreported.

    OMN-18910. ``None`` and ``0`` are different facts and must stay that way:
    zero is a writer saying "I have discarded nothing", while ``None`` is a
    writer that does not report at all, and recording the second as the first
    would publish a measured clean series over a projection nobody is
    measuring.
    """
    if isinstance(result, dict) and DELTAS_DROPPED_TOTAL_KEY in result:
        try:
            total = int(result[DELTAS_DROPPED_TOTAL_KEY])
        except (TypeError, ValueError):
            return None
        return total if total >= 0 else None
    return None


def describe_zero_row_cause(result: object, *, topic: str | None) -> str:
    """Say what a zero-row return was, for the health page (OMN-18975).

    A declared no-op names its reason. Otherwise only the handler's boolean
    result fields are quoted (``event_inserted=False``): they say which branch
    returned, and carry no identifier or payload text onto the page.
    """
    reason = read_attested_noop_reason(result, topic=topic)
    if reason is not None:
        return f"declared {reason.value}"
    if isinstance(result, dict):
        flags = sorted((k, v) for k, v in result.items() if type(v) is bool)[:4]
        if flags:
            quoted = ", ".join(f"{k}={v}" for k, v in flags)
            return f"no declared reason ({quoted})"
    return "no declared reason"


#: Per projection, what its zero-row returns have been since it last wrote.
_CAUSES_SINCE_WRITE: dict[str, dict[str, int]] = {}
_CAUSES_LOCK = threading.Lock()


def record_zero_row_cause(
    projection: str,
    topic: str,
    result: object,
    *,
    rows_upserted: int,
    rows_refused: int,
    not_applicable: int,
) -> None:
    """Tally why a dispatch wrote nothing; a write clears the projection's tally."""
    with _CAUSES_LOCK:
        if rows_upserted > 0:
            _CAUSES_SINCE_WRITE.pop(projection, None)
        elif not (rows_refused or not_applicable or topic == SUFFIX_RUNTIME_TICK):
            causes = _CAUSES_SINCE_WRITE.setdefault(projection, {})
            cause = describe_zero_row_cause(result, topic=topic)
            causes[cause] = causes.get(cause, 0) + 1


def describe_named_divergence(verdict: ModelProjectionApplyFlowVerdict) -> str:
    """The apply-divergence detail with each projection named beside its causes."""
    named: list[str] = []
    with _CAUSES_LOCK:
        for projection in verdict.diverging_projections:
            ranked = sorted(
                _CAUSES_SINCE_WRITE.get(projection, {}).items(),
                key=lambda item: (-item[1], item[0]),
            )[:3]
            text = "; ".join(f"{cause} x{count}" for cause, count in ranked)
            named.append(f"{projection} [{text or 'no zero-row return recorded'}]")
    return describe_projection_apply_divergence(
        verdict.model_copy(update={"diverging_projections": tuple(named)})
    )


def is_windowless_consumer_flow_heartbeat(
    *, contract_name: str, event_type: str, payload: object, result: object
) -> bool:
    """Recognize the consumer-flow contract's deliberate empty heartbeat.

    OMN-18992 / B23. This contract projects ``flow_window``, not node liveness.
    Only its new, explicit zero/refusal result shape can attest the no-op;
    legacy or malformed results keep the zero-write ERROR. Other heartbeat
    projections may still owe rows, so event type alone cannot exempt them.
    """
    return (
        contract_name == "projection_consumer_flow"
        and event_type == "heartbeat"
        and isinstance(payload, dict)
        and payload.get("flow_window") is None
        and isinstance(result, dict)
        and type(result.get("rows_upserted")) is int
        and result["rows_upserted"] == 0
        and result.get("flow_rows") == []
        and type(result.get(ROWS_REFUSED_KEY)) is int
        and result[ROWS_REFUSED_KEY] == 0
    )

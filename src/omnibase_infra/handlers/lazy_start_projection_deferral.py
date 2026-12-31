# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A projection the lazy-start lane left dormant is deferred, not unattached (OMN-26316).

The runtime health monitor reads the manifest of every contract the profile owns
and judges each declared projection against the live bus registry. On a lazy-start
lane (OMN-21592) most contracts are dormant: their consumers are absent from the
registry by design until a first message or request wakes them. Measured on the
dev runtime on 2026-11-24, 37 of the 38 projections without a consumer group were
dormant ones, which held ``projection_attachment`` DEGRADED and the container
unhealthy.

Which unattached projections are only waiting is graded by the consumer attach
node (OMN-28648). This module holds the readings the monitor hands it: who is
still awaiting a first request, the deferral the boot subscription demand split
already grants (OMN-21629), and the log line of the complete name lists the
capped detail cannot carry.

A dormant projection is deferred only while the front door has neither woken it
nor recorded a failed wake (``LazyStartFrontDoor.awaiting_first_request``): a
woken or failed-to-wake projection is judged by the registry again, like any other.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable

from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)

__all__: list[str] = [
    "awaiting_first_request",
    "log_unattached",
    "without_idle",
]

logger = logging.getLogger(__name__)


def awaiting_first_request() -> frozenset[str]:
    """Dormant contracts no message or request has reached yet."""
    # Imported here: lazy_start_boot_split reaches the wiring seam, which imports
    # the liveness module that imports this one.
    from omnibase_infra.handlers.lazy_start_boot_split import StoreLazyStartDormant

    front_door = StoreLazyStartDormant.front_door()
    # Nothing until the front door exists: a dormant contract nothing can wake yet
    # is not one that waits by design, so it is never excused from the check.
    return frozenset() if front_door is None else front_door.awaiting_first_request


def without_idle(
    projections: Iterable[ModelProjectionContractRef], idle: Collection[str]
) -> tuple[ModelProjectionContractRef, ...]:
    """Drop projections whose every topic a boot demand watch still awaits (OMN-21629)."""
    return tuple(
        ref
        for ref in projections
        if not ref.subscribe_topics or not set(idle).issuperset(ref.subscribe_topics)
    )


def log_unattached(unattached: Collection[str], dormant: Collection[str]) -> None:
    """Log both name lists of the ``projection_attachment`` dimension in full.

    The dimension detail names a few and counts the rest ("+31 more"): 30 of the
    38 projections the dev runtime read as unattached were named nowhere. The
    detail is capped because it ships on every /health response; a log line is
    not.
    """
    if unattached:
        logger.warning(
            "Runtime health projection_attachment: %d unattached projection(s): %s",
            len(unattached),
            ", ".join(unattached),
        )
    if dormant:
        logger.info(
            "Runtime health projection_attachment: %d dormant projection(s) "
            "awaiting their first request: %s",
            len(dormant),
            ", ".join(dormant),
        )

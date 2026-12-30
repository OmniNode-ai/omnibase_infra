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

The node is found through its own contract: ``load_consumer_attach_verdict``
imports the one class that contract names, once per process.

A dormant projection is deferred only while the front door has neither woken it
nor recorded a failed wake (``LazyStartFrontDoor.awaiting_first_request``): a
woken or failed-to-wake projection is judged by the registry again, like any other.
"""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Collection, Iterable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_result import (
    ModelConsumerAttachVerdictComputeResult,
)
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.runtime.contract_loaders.handler_routing_loader import (
    load_handler_class_info_from_contract,
)

if TYPE_CHECKING:
    from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
        ProtocolConsumerAttachVerdict,
    )
    from omnibase_infra.runtime.auto_wiring.models import (
        ModelAutoWiringManifest,
        ModelDiscoveredContract,
    )

__all__: list[str] = [
    "attach_contract_facts",
    "attach_contract_facts_of",
    "awaiting_first_request",
    "load_consumer_attach_verdict",
    "log_unattached",
    "without_idle",
]

logger = logging.getLogger(__name__)


_NODE_CONTRACT: Path = (
    Path(__file__).parents[1]
    / "nodes"
    / "node_consumer_attach_verdict_compute"
    / "contract.yaml"
)


@cache
def load_consumer_attach_verdict() -> ProtocolConsumerAttachVerdict:
    """The verdict the node contract names, built and tried once per process.

    Raises:
        ProtocolConfigurationError: the contract does not name exactly one class
            that answers a request. There is no fallback, and no error is kept.
    """
    try:
        (entry,) = load_handler_class_info_from_contract(_NODE_CONTRACT)
        module = importlib.import_module(entry["handler_module"])
        declared = getattr(module, entry["handler_class"])
        if not inspect.isclass(declared):
            raise TypeError(f"{entry['handler_class']} is not a class")
        verdict: ProtocolConsumerAttachVerdict = declared()
        answer = verdict.handle(ModelConsumerAttachVerdictComputeRequest())
        if not isinstance(answer, ModelConsumerAttachVerdictComputeResult):
            raise TypeError(f"handle answered {type(answer).__name__}")
    except Exception as error:
        raise ProtocolConfigurationError(
            f"consumer attach verdict cannot be loaded from {_NODE_CONTRACT}: "
            f"{type(error).__name__}: {error}"
        ) from error
    return verdict


def attach_contract_facts_of(
    contract: ModelDiscoveredContract,
) -> ModelAttachContractFacts:
    """The facts of one contract, as it is declared."""
    return ModelAttachContractFacts(
        name=contract.name,
        subscribe_topics=contract.event_bus.subscribe_topics
        if contract.event_bus
        else (),
        plugin_managed=bool(contract.event_bus and contract.event_bus.plugin_managed),
        has_handler_routing=contract.handler_routing is not None,
    )


def attach_contract_facts(
    manifest: ModelAutoWiringManifest,
) -> tuple[ModelAttachContractFacts, ...]:
    """The facts of every contract of ``manifest``, in its order, none left out."""
    return tuple(attach_contract_facts_of(contract) for contract in manifest.contracts)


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

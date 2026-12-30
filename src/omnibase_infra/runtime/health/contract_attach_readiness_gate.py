# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Readiness requires the wired COMMAND topics, not just the registry (OMN-17372).

Before this module, ``required_for_readiness=True`` was passed at exactly three
sites in ``service_kernel`` — the contract-registry ``registered`` /
``deregistered`` / ``heartbeat`` control topics — and at NONE of the several
hundred auto-wired command/event topics. ``EventBusKafka.get_readiness_status``
computes ``is_ready = consumers_started and required_topics_ready`` over exactly
that marked set, so ``/ready`` returned 200 as soon as those three control
topics held partition assignments: the runtime advertised itself ready with zero
command topics subscribed. A gateway POST then returned 202 (a truthful
produce-ack — see ``omninode_infra docker/onex-api/gateway_publisher.py``) and
nothing consumed the command for the next ~18 minutes. That is the "hang".

``subscribe_wired_contract_topics`` already returns a
:class:`~omnibase_infra.event_bus.model_contract_attach_result.ModelContractAttachResult`
per contract (ATTACHED / NOT_READY / FAILED) and nobody read it for readiness.
This gate reads it.

Which contracts are REQUIRED is derived from the CONTRACTS, never from a hand
list: a wired contract is required when it subscribes at least one ONEX
**command** topic (``onex.cmd.<producer>.<event-name>.v<n>``). The delegation
command topics the gateway publishes into
(``onex.cmd.omnibase-infra.delegation-request.v1`` and
``onex.cmd.omnibase-infra.delegation-inference-request.v1``) are members of that
set by construction, not by enumeration, so a contract added later is covered
without editing this module.

A required contract must be one the boot interleave will ACTUALLY ATTEMPT.
The first revision of this module derived the required set from
``manifest.contracts`` while results were produced only for the ``eligible``
subset inside ``subscribe_wired_contract_topics`` — six filters narrower — and
this module hand-mirrored exactly one of those six. One contract caught by any
of the other five was required, never recorded, and pending forever:
``/ready`` answered 503 for the life of the process, on every lane, with no
timeout to expire and no log line to read. The two filters decidable from the
contract alone live in :func:`contract_subscribes_a_command_topic`; the rest are
reported by the interleave itself through
:meth:`ContractAttachReadinessGate.exclude`, so there is ONE authority on
eligibility and a filter added to the interleave later cannot silently re-open
the wedge.

Direction of travel is one-way: this gate can only make ``/ready`` LESS
permissive. It is ANDed into ``RuntimeHostProcess.readiness_check`` through the
existing OMN-14758 supplemental-probe seam; it never marks anything ready that
the event bus considers unready, and the three contract-registry requirements
are untouched.

Related Tickets:
    - OMN-17372: readiness truth must require the wired command topics.
    - OMN-13237: the per-contract provision -> confirm-ready -> attach interleave.
    - OMN-15215: the bounded NOT_READY reconciliation loop whose later attempts
      are folded in here, so a contract that converges late flips /ready to 200
      without a restart.
    - OMN-14758: ``register_readiness_probe``, the seam this rides.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.handlers.lazy_start_boot_split import lazy_start_serving_detail
from omnibase_infra.models.health.model_attach_attempt import ModelAttachAttempt
from omnibase_infra.models.health.model_attach_contract_facts import (
    ModelAttachContractFacts,
)
from omnibase_infra.models.health.model_consumer_attach_verdict_compute_request import (
    ModelConsumerAttachVerdictComputeRequest,
)
from omnibase_infra.runtime.enums.enum_contract_attach_gate_phase import (
    EnumContractAttachGatePhase,
)
from omnibase_infra.runtime.models.model_contract_attach_gate_status import (
    ModelContractAttachGateStatus,
)

if TYPE_CHECKING:
    from omnibase_infra.event_bus.model_contract_attach_result import (
        ModelContractAttachResult,
    )
    from omnibase_infra.protocols.protocol_consumer_attach_verdict import (
        ProtocolConsumerAttachVerdict,
    )
    from omnibase_infra.runtime.auto_wiring.models import (
        ModelAutoWiringManifest,
        ModelDiscoveredContract,
    )

logger = logging.getLogger(__name__)

#: Segment index 1 of an ONEX topic carries the message kind.
_ONEX_TOPIC_PREFIX: str = "onex"
_ONEX_COMMAND_KIND: str = "cmd"
_ONEX_MIN_SEGMENTS: int = 5

#: Probe name registered on ``RuntimeHostProcess``; also the key this gate's
#: status appears under in ``/ready``'s ``supplemental_readiness`` block.
CONTRACT_ATTACH_PROBE_NAME: str = "contract_attach"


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


def contract_subscribes_a_command_topic(contract: ModelDiscoveredContract) -> bool:
    """Whether readiness requires ``contract``, as the node rules.

    A plain pass to the node, for the boot demand split.
    """
    from omnibase_infra.services.service_runtime_health_monitor import (
        load_consumer_attach_verdict,
    )

    request = ModelConsumerAttachVerdictComputeRequest(
        contracts=(attach_contract_facts_of(contract),)
    )
    return bool(
        load_consumer_attach_verdict()
        .handle(request)
        .grade_consumer_attach.gate.required_contracts
    )


def derive_required_contract_names(
    manifest: ModelAutoWiringManifest,
) -> frozenset[str]:
    """The required set of ``manifest``, as the node derives it.

    A plain pass to the node, kept while a test of another repository imports it.
    """
    from omnibase_infra.services.service_runtime_health_monitor import (
        load_consumer_attach_verdict,
    )

    return ContractAttachReadinessGate(
        attach_contract_facts(manifest),
        attach_verdict=load_consumer_attach_verdict(),
    ).required_contract_names


class ContractAttachReadinessGate:
    """AND-term for ``/ready``: every required contract must be ATTACHED.

    The gate keeps the facts of the contracts, the newest result of each and the
    exclusions, and asks the node what they amount to. Results arrive from the
    boot interleave and, later, from the bounded NOT_READY reconciliation loop,
    so a contract that converges on retry flips the gate without a restart, and
    a contract that regresses flips it back.
    """

    __slots__ = ("_contracts", "_excluded", "_results", "_roster", "_verdict")

    def __init__(
        self,
        contracts: Iterable[ModelAttachContractFacts],
        *,
        attach_verdict: ProtocolConsumerAttachVerdict,
    ) -> None:
        self._contracts: tuple[ModelAttachContractFacts, ...] = tuple(contracts)
        self._verdict = attach_verdict
        self._results: dict[str, ModelContractAttachResult] = {}
        self._excluded: dict[str, ModelContractAttachExclusion] = {}
        #: The node's required and excluded names together, once it answered.
        self._roster: frozenset[str] | None = None

    @property
    def required_contract_names(self) -> frozenset[str]:
        """The contract names this gate requires to be ATTACHED.

        While the node has answered nothing this is every given contract: a
        roster that could not be judged is never reported as empty.
        """
        if self._roster is None:
            self.status()
        if self._roster is None:
            return frozenset(contract.name for contract in self._contracts)
        return self._roster

    def exclude(self, exclusions: Sequence[ModelContractAttachExclusion]) -> None:
        """Fold in the contracts the boot interleave says it will NEVER attempt.

        This is the fix for the class of defect OMN-17372 shipped: results are
        produced only for the subset the interleave finds eligible, which
        depends on facts that do not exist until wiring has run. The node never
        lets an exclusion override a contract the interleave tried and could not
        attach.
        """
        for exclusion in exclusions:
            self._excluded[exclusion.contract_name] = exclusion

    def record(self, results: Sequence[ModelContractAttachResult]) -> None:
        """Fold attach results in; the newest result of a contract wins."""
        for result in results:
            self._results[result.contract_name] = result

    def status(self) -> ModelContractAttachGateStatus:
        """Return the typed gate status, naming the blocking contracts.

        A node that raises, or a request it refuses, gives a BLOCKED status that
        says why; nothing raises through to the boot or the probe.
        """
        try:
            request = ModelConsumerAttachVerdictComputeRequest(
                contracts=self._contracts,
                exclusions=tuple(self._excluded.values()),
                attempts=(ModelAttachAttempt(results=tuple(self._results.values())),),
            )
            status = self._verdict.handle(request).grade_consumer_attach.gate
        except Exception as error:
            failure = f"consumer attach verdict failed: {type(error).__name__}: {error}"
            if self._roster is None:
                failure += "; roster not judged"
            logger.exception("Contract-attach readiness gate: %s", failure)
            return ModelContractAttachGateStatus(
                phase=EnumContractAttachGatePhase.BLOCKED,
                ready=False,
                required_contracts=tuple(sorted(self._roster or ())),
                failure=failure,
            )
        self._roster = frozenset(status.required_contracts) | {
            exclusion.contract_name for exclusion in status.excluded_contracts
        }
        return status

    def probe(self) -> tuple[bool, dict[str, object]]:
        """The ``register_readiness_probe`` callable (OMN-14758 shape).

        Returns ``(ready, detail)``. The detail is the dumped
        :class:`ModelContractAttachGateStatus`, so a 503 body names every
        NOT_READY / FAILED / still-pending contract rather than only asserting
        that the runtime is not ready.

        OMN-18550 adds ``summary``: the same account rendered as one line, so
        the readiness failure LOG carries it too. The structured fields reach
        the ``/ready`` body; only the message reaches a reader tailing the
        container, and that reader is the one deciding whether a boot is slow
        or wedged.
        """
        gate_status = self.status()
        detail: dict[str, object] = gate_status.model_dump(mode="json")
        # ``ready`` is supplied by the probe tuple and re-added by the caller;
        # dropping it here keeps the merged supplemental block single-valued.
        detail.pop("ready", None)
        if gate_status.failure is None:
            del detail["failure"]
        detail["summary"] = gate_status.summary_line()
        # OMN-26316: the lazy-start front door's serving set and wake failures,
        # reported only; ``ready`` is never changed by it.
        detail.update(lazy_start_serving_detail())
        return gate_status.ready, detail


__all__: list[str] = [
    "CONTRACT_ATTACH_PROBE_NAME",
    "ContractAttachReadinessGate",
    "attach_contract_facts",
    "attach_contract_facts_of",
    "contract_subscribes_a_command_topic",
    "derive_required_contract_names",
]

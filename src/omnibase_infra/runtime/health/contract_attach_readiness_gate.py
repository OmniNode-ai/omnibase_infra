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


def is_command_topic(topic: str) -> bool:
    """Return True when *topic* is an ONEX command topic.

    Convention: ``onex.<kind>.<producer>.<event-name>.v<n>`` with ``<kind>``
    one of ``evt`` / ``cmd`` / ``intent``. Only ``cmd`` is a command.

    Deliberately stricter than
    ``handler_wiring._derive_message_category``: that function reads segment 1
    without checking the ``onex`` prefix or the 5-segment shape, because it
    only ever classifies topics that already passed topic-name validation. A
    readiness requirement is a fail-closed decision about which contracts may
    block traffic, so it demands the full canonical shape and treats anything
    else as not-a-command (i.e. not required) rather than guessing.
    """
    parts = topic.split(".")
    return (
        len(parts) >= _ONEX_MIN_SEGMENTS
        and parts[0] == _ONEX_TOPIC_PREFIX
        and parts[1] == _ONEX_COMMAND_KIND
    )


def contract_subscribes_a_command_topic(contract: ModelDiscoveredContract) -> bool:
    """Return True when *contract* declares at least one command subscribe topic.

    The two exclusions below are the ones decidable from the CONTRACT ALONE,
    before any wiring runs. Both drop a contract the boot interleave provably
    never attempts, so requiring it would wedge ``/ready`` at 503 forever. The
    exclusions that are only decidable from the wiring REPORT (zero registered
    dispatchers, a raw projection with no applier, an all-no-op dispatch) are
    NOT guessed at here — the interleave reports those itself through
    :meth:`ContractAttachReadinessGate.exclude`, which is the single authority.
    """
    event_bus = contract.event_bus
    if event_bus is None:
        return False
    if event_bus.plugin_managed:
        # OMN-10864: a plugin-managed contract owns its own subscription and is
        # never attached by the boot interleave, so it can never report a
        # result here. Requiring it would wedge /ready at 503 forever.
        return False
    if contract.handler_routing is None:
        # OMN-17372: a contract with no handler_routing is SKIPPED by
        # ``_prepare_contract_wiring`` ("No handler_routing declared in
        # contract"), so ``subscribe_wired_contract_topics`` drops it at the
        # outcome-is-not-WIRED filter and it can never report a result — the
        # identical failure mode as plugin_managed above.
        #
        # The identical failure mode as plugin_managed: a contract with no
        # handler_routing can never report a result, so requiring it would
        # wedge /ready at 503 forever (measured on node_contract_resolver_bridge,
        # whose subscribe declaration #3281 (OMN-18013) has since deleted).
        return False
    return any(is_command_topic(topic) for topic in event_bus.subscribe_topics)


def derive_required_contract_names(
    manifest: ModelAutoWiringManifest,
) -> frozenset[str]:
    """The required set of ``manifest``, as the node derives it.

    A plain pass to the node, kept while a test of another repository imports it.
    """
    from omnibase_infra.handlers.handler_consumer_attach_verdict import (
        HandlerConsumerAttachVerdictCompute,
    )

    return ContractAttachReadinessGate(
        ModelAttachContractFacts.from_manifest(manifest),
        attach_verdict=HandlerConsumerAttachVerdictCompute(),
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
    "contract_subscribes_a_command_topic",
    "derive_required_contract_names",
    "is_command_topic",
]

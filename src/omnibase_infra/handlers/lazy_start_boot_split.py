# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Boot only the lane's declared boot set; leave the rest dormant (OMN-21592).

Plan task A4 (section 3.11.5): on a lane whose hot-load overlay row is
``enabled`` with ``mode: on_demand`` and carries a ``lazy_start`` block, the
kernel wires only the front-door contract and the declared boot-priority set.
Every other contract the runtime profile owns is dormant: it is left out of the
manifest the kernel wires and subscribes, so its handler class is never
imported, no dispatcher is registered and no topic is provisioned for it, and
the boot's universe topic warm (which creates every declared topic) is off.
The dormant contracts are kept here for the front door, which starts each one
on its first request.

A lane with no ``lazy_start`` block boots exactly as before.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING

from omnibase_infra.handlers.contract_result_appliers import StartupWiringInputs
from omnibase_infra.models.lazy_start import ModelLazyStartPolicy
from omnibase_infra.models.model_contract_hotload_lane_overlay import (
    ModelContractHotloadLaneOverlay,
)
from omnibase_infra.runtime.auto_wiring.models import (
    ModelAutoWiringManifest,
    ModelDiscoveredContract,
)
from omnibase_infra.validation.checker_serving_skip import (
    enforce_serving_skip_guard,
)

if TYPE_CHECKING:
    from omnibase_core.models.core.model_deployment_topology import (
        ModelDeploymentTopology,
    )
    from omnibase_infra.handlers.contract_result_appliers import (
        ResultApplierDerivation,
    )
    from omnibase_infra.handlers.lazy_start_front_door import LazyStartFrontDoor
    from omnibase_infra.protocols import ProtocolDispatchResultApplier

__all__: list[str] = [
    "StoreLazyStartDormant",
    "StoreLazyStartWaker",
    "boot_manifest",
    "boot_universe_warm_enabled",
    "lazy_start_serving_detail",
    "lazy_start_policy_of_this_lane",
    "split_boot_manifest",
]

logger = logging.getLogger(__name__)


class StoreLazyStartDormant:
    """The dormant contracts and policy of this process's boot, for the front door."""

    _policy: ModelLazyStartPolicy | None = None
    _contracts: dict[str, ModelDiscoveredContract] = {}
    _front_door: LazyStartFrontDoor | None = None
    _wired: dict[str, ModelDiscoveredContract] = {}
    _provisioner: object | None = None
    _topology: ModelDeploymentTopology | None = None

    @classmethod
    def record(
        cls,
        policy: ModelLazyStartPolicy,
        dormant: tuple[ModelDiscoveredContract, ...],
        provisioner: object | None = None,
        wired: tuple[ModelDiscoveredContract, ...] = (),
    ) -> None:
        cls._topology = None
        StoreLazyStartStartupInputs.record(None)
        StoreLazyStartHandlerDependencies.record(None)
        cls._policy = policy
        cls._contracts = {contract.name: contract for contract in dormant}
        cls._wired = {contract.name: contract for contract in wired}
        cls._provisioner = provisioner

    @classmethod
    def record_topology(cls, topology: ModelDeploymentTopology | None) -> None:
        """Keep the boot's database topology beside the dormant contracts (OMN-26594)."""
        cls._topology = topology

    @classmethod
    def provisioner(cls) -> object | None:
        """The boot's topic provisioner, reused by every start."""
        return cls._provisioner

    @classmethod
    def topology(cls) -> ModelDeploymentTopology | None:
        """The boot's database topology, which a dormant db_io contract wires with (OMN-26594)."""
        return cls._topology

    @classmethod
    def policy(cls) -> ModelLazyStartPolicy | None:
        return cls._policy

    @classmethod
    def contracts(cls) -> Mapping[str, ModelDiscoveredContract]:
        return dict(cls._contracts)

    @classmethod
    def wired_contracts(cls) -> Mapping[str, ModelDiscoveredContract]:
        """The contracts wired at boot: closure edges run through them (OMN-26396)."""
        return dict(cls._wired)

    @classmethod
    def record_front_door(cls, front_door: LazyStartFrontDoor) -> None:
        """Keep the boot's front door so ``/ready`` can read its serving set (OMN-26316)."""
        cls._front_door = front_door

    @classmethod
    def front_door(cls) -> LazyStartFrontDoor | None:
        return cls._front_door

    @classmethod
    def clear(cls) -> None:
        cls._policy = None
        cls._front_door = None
        cls._contracts = {}
        cls._wired = {}
        cls._provisioner = None
        cls._topology = None
        StoreLazyStartStartupInputs.record(None)
        StoreLazyStartHandlerDependencies.record(None)
        StoreLazyStartWaker.record(None)


def lazy_start_serving_detail() -> dict[str, object]:
    """The ``lazy_start`` block of the ``/ready`` detail, or nothing (OMN-26316).

    Nothing before the policy and the front door exist.
    """
    front_door = StoreLazyStartDormant.front_door()
    if StoreLazyStartDormant.policy() is None or front_door is None:
        return {}
    status = front_door.serving_status()
    return {"lazy_start": status.model_dump(mode="json")}


class StoreLazyStartStartupInputs:
    """What start-up derives result appliers from, for the contracts woken later (OMN-21592)."""

    _inputs: StartupWiringInputs | None = None

    @classmethod
    def record(cls, inputs: StartupWiringInputs | None) -> None:
        cls._inputs = inputs

    @classmethod
    def inputs(cls) -> StartupWiringInputs | None:
        return cls._inputs


class StoreLazyStartHandlerDependencies:
    """The constructor dependencies the kernel built for its runtime-owned handlers (OMN-26594).

    A dormant contract's handler takes the same pool, producers and tracking the boot
    hands a handler of the boot set, so a lazy start wires with them.
    """

    _dependencies: dict[str, dict[str, object]] | None = None

    @classmethod
    def record(cls, dependencies: dict[str, dict[str, object]] | None) -> None:
        cls._dependencies = dependencies

    @classmethod
    def dependencies(cls) -> dict[str, dict[str, object]] | None:
        return cls._dependencies


class StoreLazyStartWaker:
    """The front door's wake of one contract by name, for callers outside the bus (OMN-26316).

    The always-wired ingress records it. The HTTP listener's mount middleware wakes a
    dormant contract through it.
    """

    _waker: Callable[[str], Awaitable[None]] | None = None

    @classmethod
    def record(cls, waker: Callable[[str], Awaitable[None]] | None) -> None:
        cls._waker = waker

    @classmethod
    def waker(cls) -> Callable[[str], Awaitable[None]] | None:
        return cls._waker


def lazy_start_policy_of_this_lane(
    environ: Mapping[str, str] | None = None,
) -> ModelLazyStartPolicy | None:
    """The lane row's lazy-start block when the row is on_demand, else None."""
    row = ModelContractHotloadLaneOverlay.row_of_this_lane(environ)
    return None if row is None else row.lazy_start_policy


def _boot_database_topology(
    environ: Mapping[str, str] | None = None,
) -> ModelDeploymentTopology | None:
    """The database topology the kernel's boot loads: the explicit profile, else None (OMN-26594).

    The kernel reads ``ONEX_DATABASE_TOPOLOGY_PROFILE`` the same way; a dormant ``db_io``
    contract wires with it or is refused.
    """
    profile = (os.environ if environ is None else environ).get(
        "ONEX_DATABASE_TOPOLOGY_PROFILE"
    )
    if profile is None:
        return None
    from omnibase_infra.topology import load_topology_profile

    return load_topology_profile(profile)


def split_boot_manifest(
    manifest: ModelAutoWiringManifest,
    policy: ModelLazyStartPolicy,
) -> tuple[ModelAutoWiringManifest, tuple[ModelDiscoveredContract, ...]]:
    """The manifest of the boot set, and the dormant contracts, in discovery order."""
    boot_set = policy.boot_set
    boot = tuple(c for c in manifest.contracts if c.name in boot_set)
    dormant = tuple(c for c in manifest.contracts if c.name not in boot_set)
    return manifest.model_copy(update={"contracts": boot}), dormant


def boot_handler_dependencies(
    dependencies: dict[str, dict[str, object]] | None,
) -> dict[str, dict[str, object]] | None:
    """Keep the runtime handler dependencies the kernel wires the boot set with, and return them (OMN-26594)."""
    StoreLazyStartHandlerDependencies.record(dependencies)
    return dependencies


def boot_wiring_inputs(
    *,
    result_appliers: dict[str, ProtocolDispatchResultApplier],
    explicit_dependencies: dict[str, dict[str, object]] | None,
    derivation: ResultApplierDerivation | None,
    placeholders: frozenset[str],
    effect_contracts: tuple[ModelDiscoveredContract, ...],
) -> StartupWiringInputs:
    """Build the start-up wiring inputs, keep them for the dormant contracts, return them."""
    inputs = StartupWiringInputs(
        result_appliers=result_appliers,
        explicit_dependencies=explicit_dependencies,
        derivation=derivation,
        placeholders=placeholders,
        effect_contracts=effect_contracts,
    )
    StoreLazyStartStartupInputs.record(inputs)
    return inputs


def boot_manifest(
    manifest: ModelAutoWiringManifest,
    provisioner: object | None = None,
    environ: Mapping[str, str] | None = None,
    topology: ModelDeploymentTopology | None = None,
) -> ModelAutoWiringManifest:
    """The kernel's boot manifest: the boot set on a lazy-start lane, else unchanged.

    A member that does not own the lane's ingress contract keeps nothing dormant.

    Every boot first runs the serving-skip guard (OMN-28028): a discovery skip that
    leaves a topic in an active domain without its consumer fails a strict boot.
    """
    enforce_serving_skip_guard(manifest, environ)
    policy = lazy_start_policy_of_this_lane(environ)
    if policy is None:
        return manifest
    if policy.ingress_contract not in {c.name for c in manifest.contracts}:
        # The ingress arms every wake of this process. A member whose node selection leaves it
        # out could wake nothing, so it wires what it owns at boot (OMN-26396).
        logger.info(
            "Lazy start: %s is not owned here, so nothing could wake a dormant contract; "
            "all %d owned contract(s) are wired at boot (OMN-26396)",
            policy.ingress_contract,
            manifest.total_discovered,
        )
        return manifest
    boot, dormant = split_boot_manifest(manifest, policy)
    StoreLazyStartDormant.record(
        policy,
        dormant,
        provisioner,
        boot.contracts,
    )
    StoreLazyStartDormant.record_topology(
        topology if topology is not None else _boot_database_topology(environ)
    )
    missing = sorted(policy.boot_set - {c.name for c in boot.contracts})
    logger.info(
        "Lazy start: %d contract(s) wired at boot, %d dormant until their first "
        "request; boot set names not owned here=%s (OMN-21592)",
        boot.total_discovered,
        len(dormant),
        missing,
    )
    return boot


def boot_universe_warm_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether boot creates every declared topic: off on a lazy-start lane."""
    source: Mapping[str, str] = os.environ if environ is None else environ
    if source.get("ONEX_BOOT_UNIVERSE_PROVISION", "1") == "0":
        return False
    return lazy_start_policy_of_this_lane(source) is None

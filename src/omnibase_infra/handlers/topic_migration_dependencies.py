# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Constructor collaborators of ``HandlerTopicMigrationExecutor`` (OMN-26338).

Auto-wiring builds the handler's required ``provisioner`` and ``drain_proof_gate``
services before it constructs the handler (the builder stays in
``runtime/auto_wiring/handler_wiring.py``, where its raw Kafka clients are not a
freestanding module), so the handler keeps a strict constructor contract and
generic resolver Step 2 stays deterministic.

The provisioner scans every installed contract when it is constructed. That scan
held the event loop for about 12 s at one CPU, so :func:`warm_topic_migration_scan`
reads the same request on a worker thread first; the synchronous construction that
follows finds the stored scan and builds the same topic set.

The same synchronous construction cannot await ``start()`` on the drain gate's
admin client and consumer, and an unstarted client refuses every request: on the
lab a CUTOVER died with ``NodeNotReadyError`` before the drain-proof gate reached
a decision (OMN-21050). :func:`build_drain_proof_dependencies` therefore returns,
beside the gate, the start call the executor awaits before it evaluates the gate.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.migration.adapter_kafka_admin_lag import AdapterKafkaAdminLag
from omnibase_infra.migration.service_consumer_lag_observer import (
    ServiceConsumerLagObserver,
)
from omnibase_infra.migration.service_drain_proof_gate import ServiceDrainProofGate
from omnibase_infra.models.event_bus.model_contract_topic_scan import (
    ModelContractTopicScan,
)
from omnibase_infra.models.node_announce.model_boot_clock import ModelBootClock

if TYPE_CHECKING:
    from aiokafka import AIOKafkaConsumer
    from aiokafka.admin import AIOKafkaAdminClient

    from omnibase_infra.runtime.auto_wiring.models import (
        ModelDiscoveredContract,
        ModelHandlerRoutingEntry,
    )

TOPIC_MIGRATION_EXECUTOR_DEPS = frozenset({"provisioner", "drain_proof_gate"})


def _start_once(
    *starts: Callable[[], Awaitable[None]],
) -> Callable[[], Awaitable[None]]:
    """Await each start once across calls; one that failed is retried."""
    pending = list(starts)
    lock = asyncio.Lock()

    async def start_pending() -> None:
        async with lock:
            while pending:
                await pending[0]()
                del pending[0]

    return start_pending


def build_drain_proof_dependencies(
    admin: AIOKafkaAdminClient, consumer: AIOKafkaConsumer
) -> dict[str, object]:
    """The drain-proof gate over unstarted clients, and the call that starts them."""
    lag_admin = AdapterKafkaAdminLag(admin, consumer)
    return {
        "drain_proof_gate": ServiceDrainProofGate(
            ServiceConsumerLagObserver(lag_admin)
        ),
        "start_lag_clients": _start_once(admin.start, consumer.start),
    }


def provisioner_dependencies(
    provisioner: object | None,
) -> dict[str, dict[str, object]]:
    """Explicit constructor dependencies that hand ``provisioner`` to the executor."""
    if provisioner is None:
        return {}
    return {"HandlerTopicMigrationExecutor": {"provisioner": provisioner}}


def required_handler_init_params(handler_cls: type) -> frozenset[str]:
    """Return the constructor parameter names a handler class takes from the runtime.

    These are the parameters with no default, and ``container`` when its default is
    a container instance: that default serves a runtime which has no container, and
    a runtime which has one must pass it (OMN-27701).
    """
    sig = inspect.signature(handler_cls)
    return frozenset(
        name
        for name, param in sig.parameters.items()
        if name != "self"
        and param.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
        and (
            param.default is inspect.Parameter.empty
            or (name == "container" and isinstance(param.default, ModelONEXContainer))
        )
    )


def _requires_migration_collaborators(entry: ModelHandlerRoutingEntry) -> bool:
    """True when the entry's handler requires exactly the migration collaborators."""
    with contextlib.suppress(Exception):  # detection only; preparation reports it
        module = importlib.import_module(entry.handler.module)
        params = required_handler_init_params(getattr(module, entry.handler.name))
        return bool(params) and params <= TOPIC_MIGRATION_EXECUTOR_DEPS
    return False


async def warm_topic_migration_scan(
    contract: ModelDiscoveredContract,
    root: Path,
    explicit_dependencies: dict[str, dict[str, object]] | None = None,
) -> None:
    """Read the provisioner's contract-topic scan of ``root`` off the loop.

    Does nothing unless a handler of the contract requires exactly the migration
    executor's collaborators. The warm read only decides where the scan runs, never
    whether wiring fails: a handler that cannot be imported, a missing contracts
    root and a failed scan are all left for the synchronous construction that
    follows, which raises the same error inside the same wiring boundary as before.
    The detection imports the handler module, so it runs on a worker thread too.
    """
    if contract.handler_routing is None or not root.is_dir():
        return
    held = explicit_dependencies or {}
    entries = [
        entry
        for entry in contract.handler_routing.handlers
        if "provisioner" not in held.get(entry.handler.name, {})
    ]
    # the detection imports each handler module, which holds the loop at one CPU
    needs = await asyncio.gather(
        *(asyncio.to_thread(_requires_migration_collaborators, e) for e in entries)
    )
    if any(needs):
        with ModelBootClock.phase("provisioner"), contextlib.suppress(Exception):
            # the synchronous construction re-raises what the warm read cannot
            await ModelContractTopicScan.read_off_loop(contracts_root=root)

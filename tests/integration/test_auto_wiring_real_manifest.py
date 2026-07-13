# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Real-manifest auto-wiring invariant test [OMN-9119].

This is the integration test that would have caught the OMN-8735 regression
(14 real handlers broke in prod) had it existed at the time.  Previous
auto-wiring tests used fake contracts with /fake/ paths and nonexistent modules.
None exercised the actual project tree.

This file does two things:
1. Calls discover_contracts() against the real installed onex.nodes entry points
   and asserts there are no actionable discovery errors.
2. Calls wire_from_manifest() against that manifest with a mock dispatch engine
   (no Kafka, no DB) and asserts total_failed == 0 (wiring phase is clean).

A failure here means a real handler in src/ cannot be imported or instantiated —
the kind of breakage that OMN-8735 introduced and that must never reach prod again.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest
from omnibase_infra.runtime.auto_wiring.models.model_discovery_error import (
    ModelDiscoveryError,
)

_KNOWN_DELETED_OCC_STUBS = {
    "node_contract_dependency_compute",
    "node_contract_dependency_effect",
    "node_contract_dependency_orchestrator",
    "node_contract_dependency_reducer",
}


def _actionable_manifest_errors(
    errors: tuple[ModelDiscoveryError, ...],
) -> list[ModelDiscoveryError]:
    """Filter stale dependency entry points that are tracked outside this repo."""
    return [
        error
        for error in errors
        if not (
            error.package_name == "onex-change-control"
            and error.entry_point_name in _KNOWN_DELETED_OCC_STUBS
        )
    ]


@pytest.mark.integration
def test_real_manifest_discovery_has_no_errors() -> None:
    """discover_contracts() against the installed onex.nodes entry points must produce zero errors.

    This is the discovery-phase gate: every entry point must load cleanly and
    every contract.yaml must parse without errors.  A failure here means a node
    was registered in pyproject.toml [project.entry-points."onex.nodes"] but its
    contract.yaml is missing, malformed, or its module cannot be imported.
    """
    manifest = discover_contracts()
    actionable_errors = _actionable_manifest_errors(manifest.errors)

    assert not actionable_errors, (
        f"discover_contracts() reported {len(actionable_errors)} actionable error(s) against the "
        f"real manifest — this is a wiring regression.\n"
        + "\n".join(
            f"  [{e.package_name}] {e.entry_point_name}: {e.error}"
            for e in actionable_errors
        )
    )
    assert manifest.total_discovered > 0, (
        "discover_contracts() found zero contracts — entry points may not be installed"
    )


# OMN-14530: contract names for which service_kernel.py hand-registers a
# DispatchResultApplier in ``auto_wiring_result_appliers``. Mirrors the kernel's
# registrations at service_kernel.py:2172/2187/2223/2267 (+ node_registration_orchestrator
# via ServiceRegistration.prepare_result_applier).
#
# Restating the kernel's dict here is itself the bug under audit — a hand-maintained
# name list that a human must remember to update. It exists ONLY so this test models
# the wiring the kernel actually performs instead of a surrogate. It dies with the dict:
# when the appliers are derived from the contract graph (OMN-14530 phase 2), delete this
# constant and derive the same set from ``consumer_purpose``.
_KERNEL_REGISTERED_RESULT_APPLIERS = frozenset(
    {
        "build_loop_orchestrator",
        "node_delegate_skill_orchestrator",
        "node_build_loop_projection_compute",
        "node_pr_state_projection_compute",
        "node_registration_orchestrator",
    }
)

# OMN-14530 RATCHET — contracts that declare consumer_purpose=audit|projection but that
# the kernel does NOT register a result applier for. Each entry is a projection that is
# SILENTLY DEAD in production: zero handlers, zero subscriptions, class never constructed.
#
#   node_ledger_projection_compute        — the platform audit ledger. event_ledger held
#                                           ZERO rows across 1,028,463 events on dev AND
#                                           prod. Repair tracked by OMN-14516.
#   node_validation_ledger_projection_compute — same mechanism, never noticed until the
#                                           OMN-14530 audit. Repair tracked by OMN-14531.
#
# THIS SET MUST ONLY EVER SHRINK. The assertion below pins it exactly, so landing a repair
# without emptying the corresponding entry fails this test — you cannot fix the ledger and
# leave the ratchet stale, and you cannot add a new dead projection without declaring it
# here in front of a reviewer. When it reaches empty, delete it and assert total_failed == 0.
_KNOWN_UNCOVERED_PROJECTION_CONTRACTS = frozenset(
    {
        "node_ledger_projection_compute",
        "node_validation_ledger_projection_compute",
    }
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_manifest_wiring_has_no_failures() -> None:
    """wire_from_manifest() against the real onex.nodes manifest must produce no unexpected failures.

    This is the wiring-phase gate: every handler module must be importable and
    every handler class must be instantiable with no constructor arguments.  A
    failure here means a handler that was working before has broken — exactly the
    OMN-8735 regression pattern (14 handlers silently broke without this gate).

    The dispatch engine is mocked to avoid Kafka/DB dependencies; event_bus=None
    skips topic subscriptions so the test runs fully offline.

    OMN-14530: this test previously passed NO ``result_appliers_by_contract`` at all,
    so it modelled a kernel that registers zero appliers — a surrogate, not the artifact
    that runs. Every consumer_purpose contract was SKIPPED inside it, and because
    ``total_failed`` does not count SKIPPED, the gate stayed green while the platform's
    audit ledger was silently unwired in production. It now passes the same applier keys
    the kernel registers, so the report reflects the real boot.
    """
    manifest = discover_contracts()

    dispatch_engine = MagicMock()
    dispatch_engine.is_frozen = False

    # Model the kernel's real applier registrations. The applier is never invoked here
    # (subscribe_immediately=False, event_bus=None); only its PRESENCE is load-bearing,
    # because that is what _raw_event_projection_enabled() gates on.
    result_appliers = {name: MagicMock() for name in _KERNEL_REGISTERED_RESULT_APPLIERS}

    report = await wire_from_manifest(
        manifest=manifest,
        dispatch_engine=dispatch_engine,
        event_bus=None,
        subscribe_immediately=False,
        result_appliers_by_contract=result_appliers,
    )

    failed_results = [r for r in report.results if str(r.outcome).endswith("FAILED")]
    failed_names = {r.contract_name for r in failed_results}

    unexpected = failed_names - _KNOWN_UNCOVERED_PROJECTION_CONTRACTS
    assert not unexpected, (
        f"wire_from_manifest() reported {len(unexpected)} UNEXPECTED failure(s) against "
        f"the real manifest — this is a wiring regression (OMN-8735 pattern).\n"
        + "\n".join(
            f"  {r.contract_name}: {r.reason}"
            for r in failed_results
            if r.contract_name in unexpected
        )
    )

    # Ratchet: a repaired projection must be removed from the known-uncovered set in the
    # same PR that repairs it, or this fails. The set only ever shrinks.
    repaired = _KNOWN_UNCOVERED_PROJECTION_CONTRACTS - failed_names
    assert not repaired, (
        f"Contract(s) {sorted(repaired)} no longer fail wiring — their result appliers "
        f"are now registered. Remove them from _KNOWN_UNCOVERED_PROJECTION_CONTRACTS "
        f"(and add them to _KERNEL_REGISTERED_RESULT_APPLIERS) in this PR. "
        f"See OMN-14530."
    )

    # Confirm no ModelOnexError was raised in the results
    error_results = [
        r for r in report.results if r.reason and "ModelOnexError" in r.reason
    ]
    assert not error_results, "ModelOnexError found in wiring results:\n" + "\n".join(
        f"  {r.contract_name}: {r.reason}" for r in error_results
    )

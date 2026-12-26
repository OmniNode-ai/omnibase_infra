# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""An unattached projection is named together with why its wiring was skipped (OMN-20708).

Measured on two lab runtimes: ``branch_claim_check_effect`` declares secrets the
runtime does not hold, so the required-secret gate drops it before wiring. The
health monitor reads a manifest that gate never touched, and reported only that
the projection had no consumer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.event_bus.enum_contract_attach_exclusion_reason import (
    EnumContractAttachExclusionReason,
)
from omnibase_infra.event_bus.enum_contract_attach_status import (
    EnumContractAttachStatus,
)
from omnibase_infra.event_bus.model_contract_attach_exclusion import (
    ModelContractAttachExclusion,
)
from omnibase_infra.event_bus.model_contract_attach_result import (
    ModelContractAttachResult,
)
from omnibase_infra.handlers.boot_readiness_checks import record_attach_gate
from omnibase_infra.models.health.model_projection_contract_ref import (
    ModelProjectionContractRef,
)
from omnibase_infra.runtime.auto_wiring.discovery import (
    discover_contracts_from_paths,
    gate_manifest_on_required_secrets,
)
from omnibase_infra.runtime.health.contract_attach_readiness_gate import (
    ContractAttachReadinessGate,
)
from omnibase_infra.runtime.health.projection_liveness import (
    describe_projection_attachment,
    evaluate_projection_liveness,
)

pytestmark = pytest.mark.unit


def _detail(*names: str) -> str:
    """The ``projection_attachment`` detail when none of *names* has a consumer."""
    verdict = evaluate_projection_liveness(
        projections=tuple(
            ModelProjectionContractRef(
                name=name, subscribe_topics=(f"onex.cmd.test.{name}.v1",)
            )
            for name in names
        ),
        attached_topics=frozenset({"onex.evt.test.something-else.v1"}),
        flow_windows=(),
    )
    return describe_projection_attachment(verdict)


def test_secret_gated_projection_names_the_absent_secrets(tmp_path: Path) -> None:
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        """
name: omn20708_secret_gated
node_type: effect
contract_version: {major: 1, minor: 0, patch: 0}
node_version: {major: 1, minor: 0, patch: 0}
event_bus:
  subscribe_topics: [onex.cmd.test.omn20708-secret-gated.v1]
secrets:
  FIRST_APP_ID: {required: true}
  SECOND_APP_KEY: {required: true}
""",
        encoding="utf-8",
    )
    manifest = discover_contracts_from_paths([contract])
    gated = gate_manifest_on_required_secrets(manifest, frozenset())
    assert not gated.contracts, "the fixture contract must be dropped by the gate"

    detail = _detail("omn20708_secret_gated")

    assert (
        "omn20708_secret_gated (required_secret_absent: "
        "FIRST_APP_ID and SECOND_APP_KEY)"
    ) in detail


def test_excluded_and_failed_attach_reasons_are_named() -> None:
    record_attach_gate(
        ContractAttachReadinessGate(()),
        (
            ModelContractAttachResult(
                contract_name="omn20708_failed",
                status=EnumContractAttachStatus.FAILED,
                detail="TimeoutError",
            ),
        ),
        (
            ModelContractAttachExclusion(
                contract_name="omn20708_excluded",
                reason=EnumContractAttachExclusionReason.NOT_WIRED,
                detail="outcome=skipped reason=No handler_routing declared",
            ),
        ),
        "omn20708",
    )

    detail = _detail("omn20708_excluded", "omn20708_failed", "omn20708_unrecorded")

    assert (
        "omn20708_excluded (not_wired: outcome=skipped reason=No handler_routing "
        "declared)"
    ) in detail
    assert "omn20708_failed (failed: TimeoutError)" in detail
    assert detail.endswith("omn20708_unrecorded"), "no reason is invented"

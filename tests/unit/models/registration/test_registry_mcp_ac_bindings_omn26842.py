# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Per-criterion proofs for OMN-26842 AC1, AC3 and AC4 that PR one can carry.

AC1 here is the row shape the projection stores (one row per node id, tools with
access_class, own kind, mcp_enabled); the cold-boot count on the dev lane table is
PR two. AC3 here is the generation rules as the model and the listing predicate
state them; the writes that enforce them are PR two. AC4 here is the predicate; the
merge order after T8 is not a code property and is PR two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from omnibase_core.enums import EnumNodeKind
from omnibase_infra.enums import EnumRegistrationState
from omnibase_infra.enums.enum_registry_listing_reason import EnumRegistryListingReason
from omnibase_infra.handlers.registry_mcp_listing.handler_registry_mcp_listing import (
    HandlerRegistryMcpListing,
)
from omnibase_infra.models.registration import (
    ModelNodeCapabilities,
    ModelNodeIntrospectionEvent,
)
from omnibase_infra.models.registration.model_registry_announcer_generation import (
    ModelRegistryAnnouncerGeneration,
)
from omnibase_infra.models.registration.model_registry_mcp_listing_request import (
    ModelRegistryMcpListingRequest,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)

pytestmark = pytest.mark.unit

R = EnumRegistryListingReason

A = UUID(int=1)
B = UUID(int=2)
C = UUID(int=3)
RT = UUID(int=100)
MODEL_DIR = (
    Path(__file__).resolve().parents[3].parent
    / "formal"
    / ("registry_generation_commit")
)


def _tool(name: str, access_class: str) -> dict[str, object]:
    slug = name.replace("_", "-")
    return {
        "tool_name": name,
        "description": name,
        "timeout_seconds": 30,
        "input_model": "pkg.models.ModelIn",
        "output_model": "pkg.models.ModelOut",
        "command_topic": f"onex.cmd.x.{slug}.v1",
        "completed_topic": f"onex.evt.x.{slug}-completed.v1",
        "failed_topic": f"onex.evt.x.{slug}-failed.v1",
        "access_class": access_class,
    }


_CONTRACTS = (
    (EnumNodeKind.ORCHESTRATOR, [_tool("plan_run", "write")]),
    (
        EnumNodeKind.EFFECT,
        [_tool("adapter_read", "read"), _tool("adapter_drop", "destructive")],
    ),
    (EnumNodeKind.COMPUTE, [_tool("score", "read")]),
)


def test_ac1_one_row_per_node_keyed_by_own_id_with_tools_and_own_kind() -> None:
    events = [
        ModelNodeIntrospectionEvent(
            node_id=uuid4(),
            node_type=kind,
            correlation_id=uuid4(),
            timestamp="2026-12-05T00:00:00+00:00",
            declared_capabilities=ModelNodeCapabilities(
                mcp={"expose": True, "tools": tools}
            ),
        )
        for kind, tools in _CONTRACTS
    ]
    rows = {
        e.node_id: ModelNodeIntrospectionEvent.model_validate(e.model_dump(mode="json"))
        for e in events
    }
    assert len(rows) == len(_CONTRACTS)
    for event, (kind, tools) in zip(events, _CONTRACTS, strict=True):
        row = rows[event.node_id]
        assert row.node_type is kind
        caps = row.declared_capabilities
        assert caps.mcp_enabled is True
        assert caps.mcp is not None
        assert [(t.tool_name, t.access_class.value) for t in caps.mcp.tools] == [
            (t["tool_name"], t["access_class"]) for t in tools
        ]
    adapter = next(r for r in rows.values() if r.node_type is EnumNodeKind.EFFECT)
    assert adapter.node_type is not EnumNodeKind.ORCHESTRATOR


def _decide(
    *,
    committed: int,
    generation: int | None,
    roster: tuple[UUID, ...] = (A,),
    node: UUID = A,
    withdrawn: bool = False,
) -> EnumRegistryListingReason:
    row = ModelRegistryMcpRowView(
        node_id=node,
        announcer_id=RT,
        state=EnumRegistrationState.ACTIVE,
        withdrawn=withdrawn,
        mcp_enabled=True,
        generation=generation,
    )
    announcer = ModelRegistryAnnouncerGeneration(
        announcer_id=RT, committed_generation=committed, sealed_roster=roster
    )
    return (
        HandlerRegistryMcpListing()
        .handle(ModelRegistryMcpListingRequest(row=row, announcer=announcer))
        .reason
    )


def test_ac3_late_older_announcement_is_superseded_and_never_listed() -> None:
    assert _decide(committed=2, generation=2) is R.LISTABLE
    assert _decide(committed=2, generation=1) is R.SUPERSEDED


def test_ac3_partial_new_boot_withdraws_nothing() -> None:
    # Generation 2 rows are staged while generation 1 stays committed.
    assert _decide(committed=1, generation=2) is R.PENDING_COMMIT
    assert _decide(committed=1, generation=1) is R.LISTABLE


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("mut_stale_commit", "Action property CommittedMonotonic is violated."),
        ("mut_no_stage", "Action property RowsChangeOnlyAtCommit is violated."),
        ("mut_no_digest", "Invariant ListedFromCommitted is violated."),
    ],
)
def test_ac3_model_checks_regression_early_withdrawal_and_bad_digest(
    mutation: str, message: str
) -> None:
    cfg = (MODEL_DIR / "Model.cfg").read_text()
    assert "CheckDigest = TRUE" in cfg
    assert "StageAnnouncements = TRUE" in cfg
    assert "CheckGeneration = TRUE" in cfg
    assert (
        f"Error: {message}" in (MODEL_DIR / "results" / f"{mutation}.out").read_text()
    )


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"committed": 2, "generation": 2, "withdrawn": True}, R.WITHDRAWN),
        ({"committed": 3, "generation": 2}, R.SUPERSEDED),
        ({"committed": 2, "generation": 2, "node": C}, R.OUTSIDE_SEALED_ROSTER),
    ],
)
def test_ac4_withdrawn_superseded_and_unsealed_rows_are_hidden(
    kwargs: dict[str, Any], reason: EnumRegistryListingReason
) -> None:
    got = _decide(**kwargs)
    assert got is reason
    assert got.is_listable is False

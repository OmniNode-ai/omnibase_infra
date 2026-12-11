# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve the listing handler from its real contract and run it (OMN-26842)."""

from __future__ import annotations

import importlib
from pathlib import Path
from uuid import UUID

import yaml

from omnibase_infra.enums import EnumRegistrationState
from omnibase_infra.enums.enum_registry_listing_reason import EnumRegistryListingReason
from omnibase_infra.models.registration.model_registry_announcer_generation import (
    ModelRegistryAnnouncerGeneration,
)
from omnibase_infra.models.registration.model_registry_mcp_listing_request import (
    ModelRegistryMcpListingRequest,
)
from omnibase_infra.models.registration.model_registry_mcp_row_view import (
    ModelRegistryMcpRowView,
)

CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_registry_mcp_listing_compute/contract.yaml"
)
NODE = UUID(int=1)
RUNTIME = UUID(int=100)


def test_contract_declared_handler_decides_a_committed_row() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    declared = contract["handler_routing"]["handlers"][0]["handler"]
    handler_cls = getattr(importlib.import_module(declared["module"]), declared["name"])
    request = ModelRegistryMcpListingRequest(
        row=ModelRegistryMcpRowView(
            node_id=NODE,
            announcer_id=RUNTIME,
            state=EnumRegistrationState.ACTIVE,
            mcp_enabled=True,
            generation=2,
        ),
        announcer=ModelRegistryAnnouncerGeneration(
            announcer_id=RUNTIME, committed_generation=2, sealed_roster=(NODE,)
        ),
    )
    result = handler_cls().handle(request)
    assert result.listable is True
    assert result.reason is EnumRegistryListingReason.LISTABLE

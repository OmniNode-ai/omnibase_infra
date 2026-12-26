# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Resolve the generation handler from its real contract and run it (OMN-26842)."""

from __future__ import annotations

import importlib
from pathlib import Path
from uuid import UUID

import yaml

from omnibase_infra.enums.enum_registry_generation_event_kind import (
    EnumRegistryGenerationEventKind,
)
from omnibase_infra.enums.enum_registry_generation_outcome import (
    EnumRegistryGenerationOutcome,
)
from omnibase_infra.models.registration.model_registry_generation_event import (
    ModelRegistryGenerationEvent,
)
from omnibase_infra.models.registration.model_registry_generation_request import (
    ModelRegistryGenerationRequest,
)
from omnibase_infra.models.registration.model_registry_generation_state import (
    ModelRegistryGenerationState,
)

CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_registry_generation_commit_compute/contract.yaml"
)
RUNTIME = UUID(int=100)


def test_contract_declared_handler_claims_a_generation() -> None:
    contract = yaml.safe_load(CONTRACT.read_text())
    declared = contract["handler_routing"]["handlers"][0]["handler"]
    handler_cls = getattr(importlib.import_module(declared["module"]), declared["name"])
    result = handler_cls().handle(
        ModelRegistryGenerationRequest(
            state=ModelRegistryGenerationState(announcer_id=RUNTIME),
            event=ModelRegistryGenerationEvent(
                kind=EnumRegistryGenerationEventKind.CLAIM,
                announcer_id=RUNTIME,
                boot_id=UUID(int=7),
            ),
        )
    )
    assert result.outcome is EnumRegistryGenerationOutcome.CLAIMED
    assert result.state.claimed_generation == 1

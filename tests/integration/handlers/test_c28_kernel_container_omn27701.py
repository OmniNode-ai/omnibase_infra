# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The kernel's boot wiring gives the C28 handler the kernel's container (OMN-27701).

Ticket: OMN-27701
"""

from __future__ import annotations

import functools
from pathlib import Path
from unittest.mock import patch

import pytest

from omnibase_core.container import ModelONEXContainer
from omnibase_infra.handlers.handler_c28_consumer_flow import HandlerC28ConsumerFlow
from omnibase_infra.runtime import MessageDispatchEngine
from omnibase_infra.runtime.auto_wiring.discovery import discover_contracts_from_paths
from omnibase_infra.runtime.auto_wiring.handler_wiring import wire_from_manifest

pytestmark = pytest.mark.integration

_NODE_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_c28_consumer_flow_effect/contract.yaml"
)


@pytest.mark.asyncio
async def test_the_boot_wiring_of_the_real_contract_hands_over_the_kernel_container() -> (
    None
):
    """The node's own contract through ``wire_from_manifest``, as the kernel calls it."""
    kernel_container = ModelONEXContainer()
    built: list[object] = []
    construct = HandlerC28ConsumerFlow.__init__

    @functools.wraps(construct)
    def _record(
        self: HandlerC28ConsumerFlow,
        *args: ModelONEXContainer,
        **kwargs: ModelONEXContainer,
    ) -> None:
        construct(self, *args, **kwargs)
        built.append(self._container)

    manifest = discover_contracts_from_paths([_NODE_CONTRACT])
    engine = MessageDispatchEngine()
    with patch.object(HandlerC28ConsumerFlow, "__init__", _record):
        report = await wire_from_manifest(
            manifest, engine, event_bus=None, container=kernel_container
        )

    assert report.total_failed == 0
    assert built == [kernel_container]

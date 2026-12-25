# SPDX-FileCopyrightText: 2026 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""A contract file decides what a failed record's dead letter says (OMN-28337).

Contract file to loader to ``EventBusSubcontractWiring`` to the real consume loop
of ``EventBusKafka``. No broker: the harness is the unit test's fake partition.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    load_event_bus_subcontract,
)
from tests.unit.event_bus.test_second_run_subcontract_subscription import (
    TOPIC,
    _Run,
)


@pytest.mark.asyncio
async def test_silent_contract_file_is_dead_lettered_as_declined(
    tmp_path: Path,
) -> None:
    contract = tmp_path / "contract.yaml"
    contract.write_text(
        "event_bus:\n"
        "  version: {major: 1, minor: 0, patch: 0}\n"
        f'  subscribe_topics: ["{TOPIC}"]\n'
    )
    subcontract = load_event_bus_subcontract(contract)
    assert subcontract is not None

    async with _Run(subcontract) as run:
        await run.until_committed(501)

    assert run.engine.calls == 1
    [letter] = run.dead_letters
    assert letter["failure_class"] == "redelivery_declined"

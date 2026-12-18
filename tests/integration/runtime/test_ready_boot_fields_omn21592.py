# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21592 -- ``/ready`` counts the parse of a real contract read from disk."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.contracts.contract_read_cache import ContractReadCache
from omnibase_infra.contracts.contract_yaml import read_contract_yaml
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from tests.helpers.runtime_helpers import make_runtime_config

NODE_CONTRACT = (
    Path(__file__).resolve().parents[3]
    / "src/omnibase_infra/nodes/node_lazy_start_ingress/contract.yaml"
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ready_body_counts_one_parse_of_a_real_contract() -> None:
    ContractReadCache.clear()
    read_contract_yaml(NODE_CONTRACT)
    read_contract_yaml(NODE_CONTRACT)

    process = RuntimeHostProcess(config=make_runtime_config())
    process._is_running = True
    await process._event_bus.start()
    process.register_readiness_probe("fixture", lambda: (True, {}))

    result = await process.readiness_check()

    supplemental = result["supplemental_readiness"]
    assert isinstance(supplemental, dict)
    parse_counts = supplemental["parse_counts"]
    assert parse_counts["contracts"]["node_lazy_start_ingress"] == 1
    assert parse_counts["total"] == 1
    assert isinstance(supplemental["time_to_ready_seconds"], float)

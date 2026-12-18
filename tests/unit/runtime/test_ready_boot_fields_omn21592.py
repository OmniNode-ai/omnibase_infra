# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21592: ``/ready`` reports ``parse_counts`` and ``time_to_ready_seconds``.

RED at the merge base: ``supplemental_readiness`` carries neither field, so the
number of parses per contract and the boot-to-first-ready time cannot be read.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from omnibase_infra.contracts.contract_read_cache import ContractReadCache
from omnibase_infra.contracts.contract_yaml import read_contract_yaml
from omnibase_infra.runtime.runtime_host_process import RuntimeHostProcess
from tests.helpers.runtime_helpers import make_runtime_config

pytestmark = pytest.mark.unit


def _write_contract(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir()
    path = directory / "contract.yaml"
    path.write_text(f"name: {name}\nnode_type: EFFECT_GENERIC\n", encoding="utf-8")
    return path


async def _supplemental(
    process: RuntimeHostProcess,
) -> dict[str, object]:
    result = await process.readiness_check()
    supplemental = result["supplemental_readiness"]
    assert isinstance(supplemental, dict)
    return supplemental


@pytest.mark.asyncio
async def test_ready_body_carries_parse_counts_and_time_to_ready(
    tmp_path: Path,
) -> None:
    ContractReadCache.clear()
    once = _write_contract(tmp_path, "node_fixture_once")
    twice = _write_contract(tmp_path, "node_fixture_twice")
    # Two reads of an unchanged file are one parse; the memo is what makes it 1.
    read_contract_yaml(once)
    read_contract_yaml(twice)
    read_contract_yaml(twice)

    process = RuntimeHostProcess(config=make_runtime_config())
    process._is_running = True
    await process._event_bus.start()
    process.register_readiness_probe("fixture", lambda: (True, {}))

    supplemental = await _supplemental(process)

    parse_counts = supplemental["parse_counts"]
    assert isinstance(parse_counts, dict)
    contracts = parse_counts["contracts"]
    assert isinstance(contracts, dict)
    assert contracts["node_fixture_once"] == 1
    assert contracts["node_fixture_twice"] == 1
    assert parse_counts["total"] == 2

    time_to_ready = supplemental["time_to_ready_seconds"]
    assert isinstance(time_to_ready, float)
    assert time_to_ready >= 0.0


@pytest.mark.asyncio
async def test_time_to_ready_is_none_until_first_ready_and_then_fixed() -> None:
    process = RuntimeHostProcess(config=make_runtime_config())
    process._is_running = True
    await process._event_bus.start()
    ready_now = {"value": False}
    process.register_readiness_probe("fixture", lambda: (ready_now["value"], {}))

    before = await _supplemental(process)
    assert "time_to_ready_seconds" in before
    assert before["time_to_ready_seconds"] is None
    # An unready answer must not be read as a blocking probe.
    assert "fixture" in before

    ready_now["value"] = True
    first = await _supplemental(process)
    second = await _supplemental(process)
    assert isinstance(first["time_to_ready_seconds"], float)
    assert second["time_to_ready_seconds"] == first["time_to_ready_seconds"]

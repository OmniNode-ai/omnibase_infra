# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""OMN-21592 AC14: a boot reads each contract's YAML at most once.

RED at the merge base: the package-node scan, the event_bus subcontract loader and
the handler contract readers each ran their own ``yaml.safe_load`` on a file the
cache had already parsed (or went on to parse), so one boot over twenty contracts
parsed each file two or more times. Real YAML constructor runs are counted per
contract name; nothing on the read path is mocked.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from omnibase_infra.contracts.contract_read_cache import ContractReadCache
from omnibase_infra.contracts.contract_yaml import read_contract_yaml
from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    load_event_bus_subcontract,
)
from omnibase_infra.runtime.runtime_host_process import (
    _discover_package_node_contracts,
)

pytestmark = pytest.mark.unit

_CONTRACT_COUNT = 20


@pytest.fixture(autouse=True)
def _fresh_read_cache() -> Iterator[None]:
    ContractReadCache.clear()
    yield
    ContractReadCache.clear()


@pytest.fixture
def parses_by_name() -> Iterator[Counter[str]]:
    """Every YAML document constructed, keyed by the contract ``name`` it holds."""
    counts: Counter[str] = Counter()
    real = yaml.constructor.BaseConstructor.get_single_data

    def counted(self: yaml.constructor.BaseConstructor) -> object:
        data = real(self)
        if isinstance(data, dict) and "name" in data:
            counts[str(data["name"])] += 1
        return data

    with patch.object(yaml.constructor.BaseConstructor, "get_single_data", counted):
        yield counts


def _write_contracts(package_root: Path) -> list[Path]:
    paths: list[Path] = []
    for index in range(_CONTRACT_COUNT):
        name = f"node_boot_fixture_{index:02d}"
        directory = package_root / "nodes" / name
        directory.mkdir(parents=True)
        path = directory / "contract.yaml"
        path.write_text(
            f"name: {name}\n"
            "node_type: EFFECT_GENERIC\n"
            "event_bus:\n"
            "  version: {major: 1, minor: 0, patch: 0}\n"
            "  subscribe_topics:\n"
            f"    - onex.evt.omn21592.fixture-{index:02d}-seen.v1\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def test_boot_reads_parse_each_contract_once(
    tmp_path: Path, parses_by_name: Counter[str]
) -> None:
    paths = _write_contracts(tmp_path)

    discovered = _discover_package_node_contracts(tmp_path)
    assert len(discovered) == _CONTRACT_COUNT
    for path in paths:
        load_event_bus_subcontract(path)
        read_contract_yaml(path)

    assert len(parses_by_name) == _CONTRACT_COUNT
    repeated = {name: n for name, n in parses_by_name.items() if n > 1}
    assert repeated == {}
    counts = ContractReadCache.parse_counts()
    assert max(counts.values()) == 1
    assert sum(counts.values()) == _CONTRACT_COUNT


def test_same_named_directories_are_not_reported_as_one_contract_read_twice(
    tmp_path: Path,
) -> None:
    first = tmp_path / "a" / "node_twin" / "contract.yaml"
    second = tmp_path / "b" / "node_twin" / "contract.yaml"
    for path in (first, second):
        path.parent.mkdir(parents=True)
        path.write_text(
            "name: node_twin\nnode_type: EFFECT_GENERIC\n", encoding="utf-8"
        )
        read_contract_yaml(path)
        read_contract_yaml(path)

    counts = ContractReadCache.parse_counts()

    assert counts == {str(first): 1, str(second): 1}

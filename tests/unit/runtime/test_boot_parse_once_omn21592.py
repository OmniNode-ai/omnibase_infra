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

import asyncio
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from omnibase_infra.contracts.contract_read_cache import ContractReadCache
from omnibase_infra.contracts.contract_yaml import read_contract_yaml
from omnibase_infra.errors import ProtocolConfigurationError
from omnibase_infra.runtime.event_bus_subcontract_wiring import (
    load_event_bus_subcontract,
)
from omnibase_infra.runtime.handler_contract_source import HandlerContractSource
from omnibase_infra.runtime.handler_plugin_loader import HandlerPluginLoader
from omnibase_infra.runtime.runtime_contract_config_loader import (
    _contract_declares_subcontract,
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
        if isinstance(data, dict):
            for key in ("name", "handler_id", "handler_name"):
                if key in data:
                    counts[str(data[key])] += 1
                    break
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


def _write_handler_contracts(root: Path, *, loader_format: bool) -> list[Path]:
    paths: list[Path] = []
    for index in range(_CONTRACT_COUNT):
        name = f"handler_boot_fixture_{index:02d}"
        directory = root / name
        directory.mkdir(parents=True)
        path = directory / "handler_contract.yaml"
        if loader_format:
            body = (
                f'handler_name: "{name}"\n'
                'handler_class: "omnibase_infra.runtime.handler_plugin_loader.HandlerPluginLoader"\n'
                'handler_type: "compute"\n'
            )
        else:
            body = (
                f'handler_id: "boot.{name}"\n'
                f'name: "{name}"\n'
                "contract_version: {major: 1, minor: 0, patch: 0}\n"
                'descriptor: {node_archetype: "compute"}\n'
                'input_model: "test.models.Input"\n'
                'output_model: "test.models.Output"\n'
            )
        path.write_text(body, encoding="utf-8")
        paths.append(path)
    return paths


def test_handler_contract_source_parses_each_contract_once(
    tmp_path: Path, parses_by_name: Counter[str]
) -> None:
    paths = _write_handler_contracts(tmp_path, loader_format=False)

    source = HandlerContractSource(contract_paths=[tmp_path])
    asyncio.run(source.discover_handlers())
    for path in paths:
        read_contract_yaml(path)  # a later boot reader of the same file

    assert len(parses_by_name) == _CONTRACT_COUNT
    assert {n: c for n, c in parses_by_name.items() if c > 1} == {}
    counts = ContractReadCache.parse_counts()
    assert len(counts) == len(paths)
    assert max(counts.values()) == 1


def test_handler_plugin_loader_parses_each_contract_once(
    tmp_path: Path, parses_by_name: Counter[str]
) -> None:
    paths = _write_handler_contracts(tmp_path, loader_format=True)

    loader = HandlerPluginLoader()
    loader.discover_and_load(["**/handler_contract.yaml"], base_path=tmp_path)
    for path in paths:
        read_contract_yaml(path)  # a later boot reader of the same file

    assert len(parses_by_name) == _CONTRACT_COUNT
    assert {n: c for n, c in parses_by_name.items() if c > 1} == {}
    counts = ContractReadCache.parse_counts()
    assert len(counts) == len(paths)
    assert max(counts.values()) == 1


def test_subcontract_probe_shares_the_cached_parse(
    tmp_path: Path, parses_by_name: Counter[str]
) -> None:
    """``_contract_declares_subcontract`` (runtime_contract_config_loader) reads via the cache."""
    path = _write_contracts(tmp_path)[0]

    assert _contract_declares_subcontract(path, "event_bus") is True
    read_contract_yaml(path)

    assert parses_by_name == {"node_boot_fixture_00": 1}


def test_dlq_replay_topics_read_shares_the_cached_parse(
    parses_by_name: Counter[str],
) -> None:
    """``_dlq_replay_subscribe_topics`` (service_kernel) reads its node contract via the cache."""
    import omnibase_infra.nodes.node_dlq_replay_effect as dlq_pkg
    from omnibase_infra.runtime.service_kernel import _dlq_replay_subscribe_topics

    assert _dlq_replay_subscribe_topics()
    read_contract_yaml(Path(str(dlq_pkg.__file__)).parent / "contract.yaml")

    assert parses_by_name["node_dlq_replay_effect"] == 1


def test_gateway_attach_config_read_shares_the_cached_parse(
    tmp_path: Path, parses_by_name: Counter[str]
) -> None:
    """The gateway_attach block read in service_kernel goes through the cache."""
    import omnibase_infra.nodes.node_gateway_attach_effect as gateway_pkg
    from omnibase_infra.runtime.service_kernel import (
        _build_runtime_handler_dependencies,
    )

    resolver_config = tmp_path / "secret_resolver.yaml"
    resolver_config.write_text("mappings: []\n", encoding="utf-8")

    with pytest.raises(ProtocolConfigurationError):  # unmapped refs, after the read
        _build_runtime_handler_dependencies(
            None, gateway_secret_resolver_config_path=resolver_config
        )
    contract = Path(str(gateway_pkg.__file__)).parent / "contract.yaml"
    read_contract_yaml(contract)

    assert parses_by_name["node_gateway_attach_effect"] == 1

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-26724 -- a topic's partitions are declared, and nothing exceeds the declared ceiling.

The operator asked why the message service holds topics with too many partitions.
The runtime policy contract now declares ``topic_partitions.default`` (what a new
topic gets when its contract names no count) and ``topic_partitions.ceiling`` (the
most any one topic may have). These tests pin three things:

* the provisioner's default is the declared default, not a literal beside it;
* a contract that asks for more partitions than the ceiling is named and refused,
  while one at the ceiling passes (known good and known bad);
* the lab broker check names a live topic above the ceiling, reading the same
  ``rpk topic list`` table the headroom check reads.

The real-corpus test counts this repository's contract tree; omnimarket's tree is
counted by ``test_topic_corpus_under_broker_ceiling_omn19998.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.event_bus.service_topic_manager import (
    ENV_TOPIC_PARTITION_CAP,
    TopicProvisioner,
)
from omnibase_infra.handlers.topic_partition_table import (
    declared_topic_partitions,
    parse_topic_partitions,
    topics_above_ceiling,
)
from omnibase_infra.runtime.models.model_runtime_policy_contract import (
    ModelRuntimePolicyContract,
)
from omnibase_infra.topics.model_topic_spec import DEFAULT_EVENT_TOPIC_PARTITIONS

_ROOT = Path(__file__).resolve().parents[2]
_POLICY = _ROOT / "contracts" / "services" / "runtime_policy.contract.yaml"
_INFRA_NODES = _ROOT / "src" / "omnibase_infra" / "nodes"


def _declared() -> tuple[int, int]:
    contract = ModelRuntimePolicyContract.model_validate(
        yaml.safe_load(_POLICY.read_text(encoding="utf-8"))
    )
    declared = declared_topic_partitions(_POLICY)
    assert declared == contract.topic_partitions
    return declared.default, declared.ceiling


def declared_partitions(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Partitions each contract topic under *root* is declared to have, uncapped."""
    monkeypatch.delenv(ENV_TOPIC_PARTITION_CAP, raising=False)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "unused:9092")
    monkeypatch.delenv("ONEX_RUNTIME_NODE_SELECTION", raising=False)
    provisioner = TopicProvisioner(contracts_root=root)
    return {spec.suffix: spec.partitions for spec in provisioner._topic_specs}


def partitions_above_ceiling(declared: dict[str, int], ceiling: int) -> list[str]:
    """One line per topic whose declared partitions pass *ceiling*."""
    return [
        f"{entry.replace('=', ': declares ')} partitions, the declared ceiling is {ceiling}"
        for entry in topics_above_ceiling(declared, ceiling)
    ]


def _topic(name: str) -> str:
    return "onex.evt." + f"omn26724.{name}.completed.v1"


def _node(root: Path, name: str, topic: str, partitions: int | None) -> None:
    node = root / name
    node.mkdir(parents=True)
    config = (
        ""
        if partitions is None
        else f"      topic_config:\n        partitions: {partitions}\n"
    )
    (node / "contract.yaml").write_text(
        f"name: {name}\ncontract_version: 1.0.0\nnode_type: EFFECT_GENERIC\n"
        f"event_bus:\n  publish_topics:\n    - topic: {topic}\n{config}"
    )


def test_policy_declares_a_default_within_its_ceiling() -> None:
    default, ceiling = _declared()
    assert 1 <= default <= ceiling


def test_provisioner_default_is_the_declared_default() -> None:
    default, _ = _declared()
    assert default == DEFAULT_EVENT_TOPIC_PARTITIONS


def test_an_undeclared_topic_gets_the_declared_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _node(tmp_path, "node_a", _topic("plain"), None)
    found = declared_partitions(tmp_path, monkeypatch)
    assert found[_topic("plain")] == _declared()[0]


def test_known_good_at_the_ceiling_known_bad_above_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, ceiling = _declared()
    _node(tmp_path, "node_ok", _topic("ok"), ceiling)
    _node(tmp_path, "node_bad", _topic("bad"), ceiling + 1)
    found = declared_partitions(tmp_path, monkeypatch)
    failures = partitions_above_ceiling(found, ceiling)
    assert len(failures) == 1
    assert _topic("bad") in failures[0]
    assert str(ceiling + 1) in failures[0]


def test_real_infra_corpus_is_within_the_declared_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ceiling = _declared()
    found = declared_partitions(_INFRA_NODES, monkeypatch)
    assert found, "the infra contract tree declared no topics"
    assert partitions_above_ceiling(found, ceiling) == []


def test_broker_table_names_a_topic_above_the_ceiling() -> None:
    _, ceiling = _declared()
    table = f"NAME  PARTITIONS  REPLICAS\nfine  {ceiling}  1\nwide  {ceiling + 1}  1\n"
    assert topics_above_ceiling(parse_topic_partitions(table), ceiling) == (
        f"wide={ceiling + 1}",
    )


def test_broker_table_without_a_partitions_column_is_refused() -> None:
    with pytest.raises(ValueError, match="PARTITIONS"):
        parse_topic_partitions("NAME  REPLICAS\nfine  1\n")

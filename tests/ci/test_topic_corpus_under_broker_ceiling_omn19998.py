# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT

"""OMN-19998 — the topic corpus stays under 75 percent of the lane broker ceiling.

WHAT BROKE. The cloud candidate smoke failed at "Provision the contract-declared
topics" because the contract corpus (2315 one-partition topics) was past the lane
broker's partition ceiling (1536), and nothing compared the two before the
provisioner Job ran. omnibase_infra#6484 raised the ceiling to 4096 at run time in
``deliver-dev-candidate-to-staging.yml``. This test is the check that was missing
between them: it counts what the provisioner Job would create and fails when the
count passes 75 percent of the ceiling that workflow sets, so the next corpus growth
is refused here, while there is still headroom, not by the broker at delivery.

THE COUNT. The infra repository's topic-provision Job manifest runs one
``TopicProvisioner`` per contract root -- this repository's ``nodes`` tree and the
omnimarket package's ``nodes`` tree -- and creates each extracted spec at
``min(spec.partitions, ONEX_TOPIC_PROVISIONER_MAX_PARTITIONS)``, the cap being 1 on
the lane. This test builds the same two provisioners and sums the same
``_creation_partitions`` per spec with the same cap.

THE CEILING. Read from the workflow step that sets it, never copied here:
``min(topic_partitions_per_shard, broker memory // topic_memory_per_partition)``,
the broker holding 1G (the infra repository's lane broker manifest).

The synthetic-tree tests run everywhere. The real-corpus tests need the omnimarket
contract tree and FAIL CLOSED when it is absent (marker ``cross_repo_consumer``: the
generic splits deselect it, the Application Database Domain Enforcement job, which
checks omnimarket out, selects it by name).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
import yaml

from omnibase_infra.event_bus.service_topic_manager import (
    ENV_TOPIC_PARTITION_CAP,
    TopicProvisioner,
)

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / ".github" / "workflows" / "deliver-dev-candidate-to-staging.yml"
_SIZING_MARK = "partition ceiling"
_INFRA_NODES = _ROOT / "src" / "omnibase_infra" / "nodes"
_LANE_PARTITION_CAP = "1"
#: The lane broker's memory: 1G, from the infra repository's broker manifest.
_BROKER_MEMORY_BYTES = 1024**3
#: The corpus may use at most this share of the ceiling.
_MAX_SHARE = 0.75


def _sizing_script(workflow_text: str) -> str:
    steps = yaml.safe_load(workflow_text)["jobs"]["candidate-boot-gate"]["steps"]
    matches = [s for s in steps if _SIZING_MARK in str(s.get("name", ""))]
    assert len(matches) == 1, (
        f"expected one {_SIZING_MARK!r} step, found {len(matches)}"
    )
    return str(matches[0]["run"])


def broker_ceiling(workflow_text: str) -> int:
    """The partition ceiling the delivery workflow sets on the lane broker."""
    script = _sizing_script(workflow_text)
    values: dict[str, int] = {}
    for key in ("topic_partitions_per_shard", "topic_memory_per_partition"):
        found = re.findall(rf"\b{key}=(\d+)", script)
        assert len(found) == 1, f"{key} must be set exactly once, found {found}"
        values[key] = int(found[0])
    return min(
        values["topic_partitions_per_shard"],
        _BROKER_MEMORY_BYTES // values["topic_memory_per_partition"],
    )


def corpus_partitions(
    roots: list[Path], monkeypatch: pytest.MonkeyPatch
) -> tuple[set[str], int]:
    """(topic names, partitions) the provisioner Job would create over *roots*.

    Each root's scan also reads the installed packages and skill manifests, so a
    topic can appear under two roots; the second pass finds it existing and creates
    nothing. The Job's result is therefore the union of names, one spec each.
    """
    monkeypatch.setenv(ENV_TOPIC_PARTITION_CAP, _LANE_PARTITION_CAP)
    monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "unused:9092")
    monkeypatch.delenv("ONEX_RUNTIME_NODE_SELECTION", raising=False)
    created: dict[str, int] = {}
    for root in roots:
        provisioner = TopicProvisioner(contracts_root=root)
        for spec in provisioner._topic_specs:
            created.setdefault(spec.suffix, provisioner._creation_partitions(spec))
    return set(created), sum(created.values())


def headroom_failure(partitions: int, ceiling: int) -> str | None:
    """None when *partitions* fits in 75 percent of *ceiling*, else the reason."""
    limit = int(ceiling * _MAX_SHARE)
    if partitions <= limit:
        return None
    return (
        f"the provisioner Job would create {partitions} partitions; the lane "
        f"broker ceiling set by deliver-dev-candidate-to-staging.yml is {ceiling} "
        f"and 75 percent of it is {limit}. Raise the ceiling in that workflow "
        "(and the broker memory it assumes) before the corpus grows past it."
    )


# --- the rule, on synthetic trees: runs everywhere ---------------------------


def _node(root: Path, name: str, topics: list[str]) -> None:
    node = root / name
    node.mkdir(parents=True)
    listed = "".join(f"    - {t}\n" for t in topics)
    (node / "contract.yaml").write_text(
        f"name: {name}\ncontract_version: 1.0.0\nnode_type: EFFECT_GENERIC\n"
        f"event_bus:\n  publish_topics:\n{listed}"
    )


def _topic(i: int) -> str:
    return f"onex.evt.omn19998.fixture{i}.completed.v1"


def test_ceiling_is_read_from_the_workflow_that_sets_it() -> None:
    assert broker_ceiling(_WORKFLOW.read_text()) == 4096


def test_headroom_rule_known_good_and_known_bad() -> None:
    assert headroom_failure(3072, 4096) is None
    message = headroom_failure(3073, 4096)
    assert message is not None
    assert "3073" in message
    assert "4096" in message


def test_counts_the_topics_of_every_root_at_the_lane_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    _node(one, "node_a", [_topic(1), _topic(2)])
    _node(two, "node_b", [_topic(3)])
    names, partitions = corpus_partitions([one, two], monkeypatch)
    assert {_topic(1), _topic(2), _topic(3)} <= names
    assert partitions == len(names)
    only_one, _ = corpus_partitions([one], monkeypatch)
    assert _topic(3) not in only_one


def test_a_lowered_ceiling_fails_the_same_synthetic_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "nodes"
    _node(root, "node_a", [_topic(i) for i in range(10)])
    names, partitions = corpus_partitions([root], monkeypatch)
    assert {_topic(i) for i in range(10)} <= names
    lowered = _WORKFLOW.read_text().replace("=7000", "=12")
    assert headroom_failure(partitions, broker_ceiling(_WORKFLOW.read_text())) is None
    message = headroom_failure(partitions, broker_ceiling(lowered))
    assert message is not None
    assert f"{partitions} partitions" in message
    assert "ceiling set by deliver-dev-candidate-to-staging.yml is 12 " in message


# --- the real corpus: fails closed when omnimarket is absent -----------------


def _omnimarket_nodes() -> Path:
    candidates = [_ROOT / ".proof-dependencies" / "omnimarket"]
    if os.environ.get("OMNIMARKET_SRC"):
        candidates.append(Path(os.environ["OMNIMARKET_SRC"]))
    if os.environ.get("OMNI_HOME"):
        candidates.append(Path(os.environ["OMNI_HOME"]) / "omnimarket")
    for base in candidates:
        nodes = base / "src" / "omnimarket" / "nodes"
        if nodes.is_dir() and any(nodes.rglob("contract.yaml")):
            return nodes
    pytest.fail(
        "the omnimarket contract tree is unresolvable (looked in "
        f"{[str(c) for c in candidates]}); the provisioner Job counts it, so this "
        "check cannot pass without it"
    )


@pytest.mark.cross_repo_consumer
def test_real_corpus_is_under_75_percent_of_the_broker_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names, partitions = corpus_partitions(
        [_INFRA_NODES, _omnimarket_nodes()], monkeypatch
    )
    assert len(names) == partitions, "the lane cap is one partition per topic"
    failure = headroom_failure(partitions, broker_ceiling(_WORKFLOW.read_text()))
    assert failure is None, failure


@pytest.mark.cross_repo_consumer
def test_real_corpus_fails_against_the_pre_6484_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: the same count fails at the ceiling the smoke died on."""
    _, partitions = corpus_partitions([_INFRA_NODES, _omnimarket_nodes()], monkeypatch)
    pre_6484 = (
        _WORKFLOW.read_text().replace("=7000", "=1536").replace("=262144", "=524288")
    )
    assert broker_ceiling(pre_6484) == 1536
    message = headroom_failure(partitions, broker_ceiling(pre_6484))
    assert message is not None
    assert str(partitions) in message and "1536" in message

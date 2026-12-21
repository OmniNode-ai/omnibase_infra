# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The C28 bus lane access's settings, read from the C28 node's contract (OMN-28024).

Composition root: the handler resolves ``ModelC28LaneSettings`` from its container, and a runtime
that registered none gets the ones this builds from the node's own contract, so the topics and the
kinds are declared once, in ``node_c28_consumer_flow_effect/contract.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import yaml

from omnibase_infra.models.model_c28_lane_kind import ModelC28LaneKind
from omnibase_infra.models.model_c28_lane_settings import ModelC28LaneSettings

_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "nodes"
    / "node_c28_consumer_flow_effect"
    / "contract.yaml"
)


def c28_lane_settings(contract_path: Path = _CONTRACT) -> ModelC28LaneSettings:
    """The lane's topics and kinds from one C28 node contract; a missing key is an error."""
    raw = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"contract {contract_path} must contain a mapping")
    topics = raw.get("consumer_flow_topics")
    kinds = raw.get("consumer_flow_kinds")
    if not isinstance(topics, dict) or not isinstance(kinds, list):
        raise ValueError(
            f"contract {contract_path} must declare consumer_flow_topics and consumer_flow_kinds"
        )
    return ModelC28LaneSettings(
        exposure_topic=_topic(topics, "exposure", "snapshot", contract_path),
        applied_topic=_topic(topics, "applied", "evt", contract_path),
        seam_dlq_topic=_topic(topics, "seam_dlq", "dlq", contract_path),
        kinds=tuple(
            ModelC28LaneKind(
                kind=str(row["kind"]),
                group_prefix=str(row["group_prefix"]),
                topic=_topic(topics, str(row["topic"]), "evt", contract_path),
                counter=str(row["counter"]),
            )
            for row in cast("list[dict[str, object]]", kinds)
        ),
    )


def _topic(topics: dict[str, object], name: str, kind: str, path: Path) -> str:
    topic = topics.get(name)
    if not isinstance(topic, str) or not topic.startswith(f"onex.{kind}."):
        raise ValueError(f"contract {path} has no {kind} topic for {name}")
    return topic

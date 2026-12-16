# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""Per-topic partition counts read from a broker, judged against the declared ceiling (OMN-26724)."""

from __future__ import annotations

from pathlib import Path

import yaml

from omnibase_infra.models.model_topic_partitions import ModelTopicPartitions


def declared_topic_partitions(policy_path: Path) -> ModelTopicPartitions:
    """The ``topic_partitions`` block of the runtime policy contract at *policy_path*."""
    document = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    return ModelTopicPartitions.model_validate(document["topic_partitions"])


def parse_topic_partitions(table: str) -> dict[str, int]:
    """Each topic's PARTITIONS value from an `rpk topic list` table.

    The PARTITIONS column is located by its header label, never a position, since
    column order is not stable across rpk versions. A table with no header, or a
    header without that column, is refused rather than read as an empty broker.
    """
    lines = table.splitlines()
    if not lines:
        raise ValueError("rpk topic list produced no output")
    header = lines[0].split()
    if "PARTITIONS" not in header:
        raise ValueError(
            f"rpk topic list header missing PARTITIONS column: {lines[0]!r}"
        )
    column = header.index("PARTITIONS")
    topics: dict[str, int] = {}
    for line in lines[1:]:
        fields = line.split()
        if len(fields) > column and fields[column].isdigit():
            topics[fields[0]] = int(fields[column])
    return topics


def topics_above_ceiling(topics: dict[str, int], ceiling: int) -> tuple[str, ...]:
    """``name=partitions`` for every topic holding more partitions than *ceiling*."""
    return tuple(
        f"{name}={count}" for name, count in sorted(topics.items()) if count > ceiling
    )

# SPDX-FileCopyrightText: 2025 OmniNode.ai Inc.
# SPDX-License-Identifier: MIT
"""The shipped runtime policy's partition ceiling judges a broker table (OMN-26724).

Reads the real ``runtime_policy.contract.yaml`` from disk through the policy model
the runtime loads, then judges an ``rpk topic list`` table with the ceiling it
declares: a topic at the ceiling passes (known good), one above it is named
(known bad). The provisioner's constant must equal the declared default.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from omnibase_infra.handlers.topic_partition_table import (
    declared_topic_partitions,
    parse_topic_partitions,
    topics_above_ceiling,
)
from omnibase_infra.runtime.models.model_runtime_policy_contract import (
    ModelRuntimePolicyContract,
)
from omnibase_infra.topics.model_topic_spec import DEFAULT_EVENT_TOPIC_PARTITIONS

pytestmark = pytest.mark.integration

POLICY = (
    Path(__file__).resolve().parents[3]
    / "contracts"
    / "services"
    / "runtime_policy.contract.yaml"
)


def _ceiling() -> int:
    contract = ModelRuntimePolicyContract.model_validate(
        yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    )
    declared = declared_topic_partitions(POLICY)
    assert declared == contract.topic_partitions
    assert declared.default == DEFAULT_EVENT_TOPIC_PARTITIONS
    return declared.ceiling


def test_broker_at_the_declared_ceiling_passes() -> None:
    ceiling = _ceiling()
    table = f"NAME  PARTITIONS  REPLICAS\na  {ceiling}  1\nb  1  1\n"
    assert topics_above_ceiling(parse_topic_partitions(table), ceiling) == ()


def test_broker_above_the_declared_ceiling_is_named() -> None:
    ceiling = _ceiling()
    table = f"NAME  PARTITIONS  REPLICAS\na  {ceiling}  1\nwide  {ceiling + 1}  1\n"
    assert topics_above_ceiling(parse_topic_partitions(table), ceiling) == (
        f"wide={ceiling + 1}",
    )
